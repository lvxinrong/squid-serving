from pathlib import Path

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import sample_next
from squid_serving.batch_padding import pad_past_kv_left
from squid_serving.runtime import run_generation
from squid_serving.batch_executor import (
    commit_batch_results,
    execute_batch,
    prepare_batch,
)
from squid_serving.batch_types import BatchRequestContext
from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
)
from squid_serving.batch_runtime import BatchRequestResult
from squid_serving.batch_step import (
    BatchStepState,
    decode_one_step,
    finalize_batch_step,
    start_batch_step,
    merge_batch_step_states,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
)






SERVING_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = (
    SERVING_ROOT.parent
    / "squid-llms"
    / "data/model_pth/qwen3/qwen3-0_6b"
)

class CountingModel:
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.model(*args, **kwargs)



def prefill(model, input_ids):
    with torch.no_grad():
        _, past_kv = model(
            input_ids,
            past_kv=None,
            use_cache=True,
            position_offset=0,
        )

    return past_kv


def compare_past(batch_past, serial_past, row, pad_length):
    max_diff = 0.0

    for batch_layer, serial_layer in zip(
        batch_past,
        serial_past,
    ):
        for batch_tensor, serial_tensor in zip(
            batch_layer,
            serial_layer,
        ):
            current = batch_tensor[
                row:row + 1,
                :,
                pad_length:,
                :,
            ]

            torch.testing.assert_close(
                current,
                serial_tensor,
                rtol=1e-4,
                atol=1e-4,
            )
            max_diff = max(
                max_diff,
                (current - serial_tensor)
                .abs()
                .max()
                .item(),
            )

    return max_diff


def main():
    device = torch.device("cpu")
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()
    model = CountingModel(model)

    input_a = torch.tensor(
        [[1, 2]],
        dtype=torch.long,
        device=device,
    )
    input_b = torch.tensor(
        [[5, 6, 7, 8]],
        dtype=torch.long,
        device=device,
    )

    past_a = prefill(model, input_a)
    past_b = prefill(model, input_b)

    padded_past, history_mask = pad_past_kv_left(
        [
            SessionCacheEntry(
                token_ids=(1, 2),
                past_kv=past_a,
                cached_token_count=2,
            ),
            SessionCacheEntry(
                token_ids=(5, 6, 7, 8),
                past_kv=past_b,
                cached_token_count=4,
            ),
        ],
        device=device,
    )

    current_a = torch.tensor(
        [[9]],
        dtype=torch.long,
        device=device,
    )
    current_b = torch.tensor(
        [[11]],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        serial_logits_a, serial_past_a = model(
            current_a,
            past_kv=past_a,
            use_cache=True,
            position_offset=2,
        )
        serial_logits_b, serial_past_b = model(
            current_b,
            past_kv=past_b,
            use_cache=True,
            position_offset=4,
        )

        batch_logits, batch_past = model(
            torch.cat([current_a, current_b], dim=0),
            past_kv=padded_past,
            use_cache=True,
            position_offsets=[2, 4],
            history_mask=history_mask,
        )

    logits_diffs = []

    for index, serial_logits in enumerate((
        serial_logits_a,
        serial_logits_b,
    )):
        current = batch_logits[index:index + 1]

        torch.testing.assert_close(
            current,
            serial_logits,
            rtol=1e-4,
            atol=1e-4,
        )
        logits_diffs.append(
            (current - serial_logits).abs().max().item()
        )

        serial_next = sample_next(
            serial_logits[:, -1, :],
            temperature=0.0,
        )
        batch_next = sample_next(
            batch_logits[index:index + 1, -1, :],
            temperature=0.0,
        )

        assert torch.equal(serial_next, batch_next)
        print(
            f"request_{index}_next_token="
            f"{batch_next.item()}"
        )

    max_kv_diff = max(
        compare_past(
            batch_past,
            serial_past_a,
            row=0,
            pad_length=2,
        ),
        compare_past(
            batch_past,
            serial_past_b,
            row=1,
            pad_length=0,
        ),
    )

    print(f"history_mask={history_mask.tolist()}")
    print(f"batch_logits_shape={tuple(batch_logits.shape)}")
    print(f"max_logits_diff={max(logits_diffs)}")
    print(f"max_kv_diff={max_kv_diff}")
    print("Full Qwen variable-past decode matches serial results")

    cache_manager = InMemoryKVCacheManager()
    cache_manager.save(
        "session-a",
        SessionCacheEntry(
            token_ids=(1, 2),
            past_kv=past_a,
            cached_token_count=2,
        ),
    )
    cache_manager.save(
        "session-b",
        SessionCacheEntry(
            token_ids=(5, 6, 7, 8),
            past_kv=past_b,
            cached_token_count=4,
        ),
    )

    contexts = [
        BatchRequestContext(
            request_id="request-a",
            session_id="session-a",
            original_index=0,
            input_ids=[1, 2, 9],
        ),
        BatchRequestContext(
            request_id="request-b",
            session_id="session-b",
            original_index=1,
            input_ids=[5, 6, 7, 8, 11],
        ),
    ]

    prepared = prepare_batch(
        device,
        cache_manager,
        contexts,
    )

    assert prepared.position_offsets == [2, 4]
    assert prepared.pad_lengths == [2, 0]


    model.calls = 0
    serial_generation_results = [
        run_generation(
            model,
            current_a,
            max_new_tokens=3,
            eos_id=None,
            past_kv=past_a,
            position_offset=2,
        ),
        run_generation(
            model,
            current_b,
            max_new_tokens=3,
            eos_id=None,
            past_kv=past_b,
            position_offset=4,
        ),
    ]
    serial_generation_calls = model.calls

    model.calls = 0
    batch_generation = execute_batch(
        model,
        prepared,
        max_new_tokens=3,
        eos_id=None,
    )

    batch_generation_calls = model.calls

    assert serial_generation_calls == 6
    assert batch_generation_calls == 3

    for index, serial_result in enumerate(
        serial_generation_results
    ):
        batch_request = batch_generation.requests[index]
        pad_length = 2 if index == 0 else 0

        assert batch_request.generated_token_ids == (
            serial_result.generated_token_ids
        )
        assert batch_request.finish_reason == (
            serial_result.finish_reason
        )
        assert batch_request.num_computed_tokens == (
            serial_result.num_computed_tokens
        )

        max_diff = compare_past(
            batch_request.past_kv,
            serial_result.past_kv,
            row=0,
            pad_length=pad_length,
        )

        print(
            f"request_{index}_generated="
            f"{batch_request.generated_token_ids}"
        )
        print(
            f"request_{index}_num_computed_tokens="
            f"{batch_request.num_computed_tokens}"
        )
        print(f"request_{index}_max_kv_diff={max_diff}")

    commit_batch_results(
        cache_manager,
        contexts,
        batch_generation,
        pad_lengths=prepared.pad_lengths,
    )

    for index, context in enumerate(contexts):
        entry = cache_manager.get(context.session_id)
        expected_cached = 5 if index == 0 else 7
        expected_token_ids = 6 if index == 0 else 8

        assert entry.cached_token_count == expected_cached
        assert len(entry.token_ids) == expected_token_ids

        for layer in entry.past_kv:
            for tensor in layer:
                assert tensor.shape[0] == 1
                assert tensor.shape[2] == expected_cached

        print(
            f"{context.session_id}_saved_token_ids="
            f"{len(entry.token_ids)}"
        )
        print(
            f"{context.session_id}_cached_token_count="
            f"{entry.cached_token_count}"
        )


    print(f"serial_generation_calls={serial_generation_calls}")
    print(f"batch_generation_calls={batch_generation_calls}")
    print("Multi-step variable batch matches serial generation")

    first_tokens = sample_next(
        batch_logits[:, -1, :],
        temperature=0.0,
    )

    step_state = BatchStepState(
        contexts=contexts,
        active_indices=[0, 1],
        next_tokens=first_tokens,
        past_kv=batch_past,
        position_offsets=[3, 5],
        history_mask=torch.cat([
            history_mask,
            torch.ones(
                (2, 1),
                dtype=torch.bool,
                device=device,
            ),
        ], dim=1),
        results=[
            BatchRequestResult(
                generated_token_ids=[2],
                past_kv=None,
                num_computed_tokens=3,
                finish_reason="length",
            ),
            BatchRequestResult(
                generated_token_ids=[323],
                past_kv=None,
                num_computed_tokens=5,
                finish_reason="length",
            ),
        ],
    )

    model.calls = 0
    decode_one_step(
        model,
        step_state,
        eos_id=None,
    )
    decode_one_step(
        model,
        step_state,
        eos_id=None,
    )
    finalize_batch_step(step_state)

    assert model.calls == 2

    for index, serial_result in enumerate(
        serial_generation_results
    ):
        step_request = step_state.results[index]
        pad_length = 2 if index == 0 else 0

        assert step_request.generated_token_ids == (
            serial_result.generated_token_ids
        )
        assert step_request.num_computed_tokens == (
            serial_result.num_computed_tokens
        )

        max_diff = compare_past(
            step_request.past_kv,
            serial_result.past_kv,
            row=0,
            pad_length=pad_length,
        )
        print(
            f"step_request_{index}_generated="
            f"{step_request.generated_token_ids}"
        )
        print(f"step_request_{index}_max_kv_diff={max_diff}")

    print("Single-step decode matches monolithic batch generation")

    context_c = BatchRequestContext(
        request_id="request-c",
        session_id="session-c",
        original_index=2,
        input_ids=[13, 14],
    )
    input_c = torch.tensor(
        [[13, 14]],
        dtype=torch.long,
        device=device,
    )

    model.calls = 0
    state_c = start_batch_step(
        model,
        [context_c],
        input_c,
        eos_id=None,
    )
    assert model.calls == 1

    finalize_batch_step(state_c)
    serial_c = run_generation(
        model,
        input_c,
        max_new_tokens=1,
        eos_id=None,
    )

    assert state_c.results[0].generated_token_ids == (
        serial_c.generated_token_ids
    )
    assert state_c.results[0].num_computed_tokens == 2
    assert state_c.position_offsets == [2]
    assert state_c.history_mask.tolist() == [[True, True]]

    compare_past(
        state_c.results[0].past_kv,
        serial_c.past_kv,
        row=0,
        pad_length=0,
    )

    print(
        f"request_c_first_token="
        f"{state_c.results[0].generated_token_ids}"
    )
    print("New request prefill produces a valid BatchStepState")

    merged = merge_batch_step_states(
        step_state,
        state_c,
        device=device,
    )

    assert merged.active_indices == [0, 1, 2]
    assert merged.next_tokens.shape == (3, 1)
    assert merged.position_offsets == [5, 7, 2]
    assert merged.history_mask.shape == (3, 7)

    model.calls = 0
    decode_one_step(
        model,
        merged,
        eos_id=None,
    )
    finalize_batch_step(merged)

    assert model.calls == 1

    serial_a4 = run_generation(
        model,
        current_a,
        max_new_tokens=4,
        eos_id=None,
        past_kv=past_a,
        position_offset=2,
    )
    serial_b4 = run_generation(
        model,
        current_b,
        max_new_tokens=4,
        eos_id=None,
        past_kv=past_b,
        position_offset=4,
    )
    serial_c2 = run_generation(
        model,
        input_c,
        max_new_tokens=2,
        eos_id=None,
    )

    expected_results = [
        serial_a4,
        serial_b4,
        serial_c2,
    ]
    pad_lengths = [2, 0, 5]

    for index, expected in enumerate(expected_results):
        merged_request = merged.results[index]

        assert merged_request.generated_token_ids == (
            expected.generated_token_ids
        )
        assert merged_request.num_computed_tokens == (
            expected.num_computed_tokens
        )

        max_diff = compare_past(
            merged_request.past_kv,
            expected.past_kv,
            row=0,
            pad_length=pad_lengths[index],
        )
        print(
            f"merged_request_{index}_generated="
            f"{merged_request.generated_token_ids}"
        )
        print(f"merged_request_{index}_max_kv_diff={max_diff}")

    print("C joins A and B before one shared decode step")

    auto_input_b = torch.tensor(
        [[5, 6]],
        dtype=torch.long,
        device=device,
    )
    auto_inputs = [input_a, auto_input_b, input_c]
    auto_num_tokens = [3, 4, 3]

    model.calls = 0
    auto_serial_results = [
        run_generation(
            model,
            input_ids,
            max_new_tokens=num_tokens,
            eos_id=None,
        )
        for input_ids, num_tokens in zip(
            auto_inputs,
            auto_num_tokens,
        )
    ]
    auto_serial_calls = model.calls

    model.calls = 0
    auto_runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=device,
        max_batch_size=3,
    )

    auto_results = {}
    auto_contexts = {}
    auto_events = []

    auto_token_events = []


    for index in range(2):
        auto_runner.submit(
            request_id=f"auto-{index}",
            session_id=f"auto-session-{index}",
            input_ids=auto_inputs[index][0].tolist(),
            num_tokens=auto_num_tokens[index],
        )

    for _ in range(2):
        auto_runner.run_step()
        auto_events.extend(auto_runner.drain_events())
        auto_token_events.extend(
            auto_runner.drain_token_events()
        )
        assert auto_runner.drain_finished() == []

    assert auto_runner.step == 2

    auto_runner.submit(
        request_id="auto-2",
        session_id="auto-session-2",
        input_ids=auto_inputs[2][0].tolist(),
        num_tokens=auto_num_tokens[2],
    )

    while auto_runner._has_work():
        auto_runner.run_step()
        auto_events.extend(auto_runner.drain_events())
        auto_token_events.extend(
            auto_runner.drain_token_events()
        )

        for context, result in auto_runner.drain_finished():
            auto_contexts[context.request_id] = context
            auto_results[context.request_id] = result


    auto_runner_calls = model.calls

    assert auto_runner.token_events == []
    assert auto_serial_calls == 10
    # assert auto_runner_calls == 5
    assert len(auto_events) == 8

    assert auto_runner.pending == []
    assert auto_runner.waiting == []
    assert auto_runner.requests == []
    assert auto_runner.finished == set()
    assert auto_runner.all_results == {}
    assert auto_runner.events == []
    assert auto_runner.state is None

    ordered_auto_results = [
        auto_results[f"auto-{index}"]
        for index in range(3)
    ]

    assert len(auto_token_events) == 10
    assert sum(
        event.phase == "prefill"
        for event in auto_token_events
    ) == 3
    assert sum(
        event.phase == "decode"
        for event in auto_token_events
    ) == 7

    event_token_ids = {
        f"auto-{index}": []
        for index in range(3)
    }
    for event in auto_token_events:
        event_token_ids[event.request_id].append(
            event.token_id
        )

    for index in range(3):
        assert event_token_ids[f"auto-{index}"] == (
            auto_results[f"auto-{index}"].generated_token_ids
        )

    assert [
        (event.step, event.phase)
        for event in auto_token_events
        if event.request_id == "auto-2"
    ] == [
        (2, "prefill"),
        (2, "decode"),
        (3, "decode"),
    ]


    assert [
        auto_contexts[f"auto-{index}"].original_index
        for index in range(3)
    ] == [0, 1, 2]

    for index, (actual, expected) in enumerate(zip(
        ordered_auto_results,
        auto_serial_results,
    )):
        assert actual.generated_token_ids == (
            expected.generated_token_ids
        )
        assert actual.num_computed_tokens == (
            expected.num_computed_tokens
        )
        assert actual.finish_reason == expected.finish_reason

        physical_length = actual.past_kv[0][0].shape[2]
        pad_length = (
            physical_length - actual.num_computed_tokens
        )

        max_diff = compare_past(
            actual.past_kv,
            expected.past_kv,
            row=0,
            pad_length=pad_length,
        )

        print(
            f"auto_request_{index}_generated="
            f"{actual.generated_token_ids}"
        )
        print(f"auto_request_{index}_pad_length={pad_length}")
        print(f"auto_request_{index}_max_kv_diff={max_diff}")

    print(f"auto_serial_calls={auto_serial_calls}")
    print(f"auto_runner_calls={auto_runner_calls}")
    print(
        "Drained continuous runner matches "
        "serial Qwen generation"
    )

    print(f"auto_token_event_count={len(auto_token_events)}")
    print(f"auto_event_token_ids={event_token_ids}")
    print("Token events reconstruct every Qwen request")









if __name__ == "__main__":
    main()
