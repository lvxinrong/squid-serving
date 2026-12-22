from pathlib import Path

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from squid_serving.runtime import run_generation
from squid_serving.batch_executor import (
    commit_batch_results,
    execute_batch,
    prepare_batch,
)
from squid_serving.batch_types import BatchRequestContext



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


def compare_past(batch_past, serial_past, pad_length):
    max_diff = 0.0

    for batch_layer, serial_layer in zip(
        batch_past,
        serial_past,
    ):
        for batch_tensor, serial_tensor in zip(
            batch_layer,
            serial_layer,
        ):
            current = batch_tensor[:, :, pad_length:, :]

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

    prompt_a = torch.tensor(
        [[1, 2]],
        dtype=torch.long,
        device=device,
    )
    prompt_b = torch.tensor(
        [[5, 6, 7, 8]],
        dtype=torch.long,
        device=device,
    )

    past_a = prefill(model, prompt_a)
    past_b = prefill(model, prompt_b)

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

    reuse_a = resolve_cache_reuse(
        cache_manager.get("session-a"),
        [1, 2, 9],
    )
    reuse_b = resolve_cache_reuse(
        cache_manager.get("session-b"),
        [5, 6, 7, 8, 10, 11],
    )

    assert reuse_a.input_ids == [9]
    assert reuse_b.input_ids == [10, 11]

    model.calls = 0
    serial_results = [
        run_generation(
            model,
            torch.tensor(
                [reuse_a.input_ids],
                dtype=torch.long,
                device=device,
            ),
            max_new_tokens=4,
            eos_id=None,
            past_kv=reuse_a.past_kv,
            position_offset=reuse_a.position_offset,
        ),
        run_generation(
            model,
            torch.tensor(
                [reuse_b.input_ids],
                dtype=torch.long,
                device=device,
            ),
            max_new_tokens=4,
            eos_id=None,
            past_kv=reuse_b.past_kv,
            position_offset=reuse_b.position_offset,
        ),
    ]
    serial_calls = model.calls

    contexts = [
        BatchRequestContext(
            request_id="request-a-2",
            session_id="session-a",
            original_index=0,
            input_ids=[1, 2, 9],
        ),
        BatchRequestContext(
            request_id="request-b-2",
            session_id="session-b",
            original_index=1,
            input_ids=[5, 6, 7, 8, 10, 11],
        ),
    ]

    prepared = prepare_batch(
        device,
        cache_manager,
        contexts,
    )

    assert prepared.input_ids is None
    assert prepared.position_offsets == [2, 4]

    model.calls = 0
    staged = execute_batch(
        model,
        prepared,
        max_new_tokens=4,
        eos_id=None,
    )

    staged_generated = [
        request.generated_token_ids
        for request in staged.requests
    ]

    assert staged.pad_lengths == [3, 0]


    for index, serial_result in enumerate(serial_results):
        assert staged_generated[index] == (
            serial_result.generated_token_ids
        )
        assert staged.requests[index].num_computed_tokens == (
            serial_result.num_computed_tokens
        )


        max_diff = compare_past(
            staged.requests[index].past_kv,
            serial_result.past_kv,
            pad_length=staged.pad_lengths[index],
        )
        print(f"request_{index}_generated={staged_generated[index]}")
        print(f"request_{index}_max_kv_diff={max_diff}")

    commit_batch_results(
        cache_manager,
        contexts,
        staged,
    )

    for index, context in enumerate(contexts):
        entry = cache_manager.get(context.session_id)
        expected_cached = 6 if index == 0 else 9
        expected_token_ids = 7 if index == 0 else 10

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


    print(f"serial_forward_calls={serial_calls}")
    print(f"staged_forward_calls={model.calls}")
    print("Different input lengths use separate prefill and shared decode")


if __name__ == "__main__":
    main()
