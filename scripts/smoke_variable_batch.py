from pathlib import Path

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import sample_next
from squid_serving.batch_padding import pad_past_kv_left
from squid_serving.batch_runtime import run_variable_batch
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



if __name__ == "__main__":
    main()
