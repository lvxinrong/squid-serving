from pathlib import Path

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.batch_types import BatchRequestContext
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


def compare_request(name, batch_request, serial_result):
    assert batch_request.generated_token_ids == (
        serial_result.generated_token_ids
    )
    assert batch_request.num_computed_tokens == (
        serial_result.num_computed_tokens
    )

    max_diff = 0.0

    for batch_layer, serial_layer in zip(
        batch_request.past_kv,
        serial_result.past_kv,
    ):
        for batch_tensor, serial_tensor in zip(
            batch_layer,
            serial_layer,
        ):
            assert batch_tensor.shape == serial_tensor.shape

            torch.testing.assert_close(
                batch_tensor,
                serial_tensor,
                rtol=1e-4,
                atol=1e-4,
            )
            max_diff = max(
                max_diff,
                (batch_tensor - serial_tensor)
                .abs()
                .max()
                .item(),
            )

    print(f"{name}_generated={batch_request.generated_token_ids}")
    print(
        f"{name}_num_computed_tokens="
        f"{batch_request.num_computed_tokens}"
    )
    print(f"{name}_max_kv_diff={max_diff}")


def prefill(model, input_ids):
    with torch.no_grad():
        _, past_kv = model(
            input_ids,
            past_kv=None,
            use_cache=True,
            position_offset=0,
        )

    return past_kv


def main():
    device = torch.device("cpu")
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()
    model = CountingModel(model)

    input_a = torch.tensor(
        [[1, 2, 3, 4]],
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

    cache_manager = InMemoryKVCacheManager()
    cache_manager.save(
        "session-a",
        SessionCacheEntry(
            token_ids=tuple(input_a[0].tolist()),
            past_kv=past_a,
            cached_token_count=4,
        ),
    )
    cache_manager.save(
        "session-b",
        SessionCacheEntry(
            token_ids=tuple(input_b[0].tolist()),
            past_kv=past_b,
            cached_token_count=4,
        ),
    )

    contexts = [
        BatchRequestContext(
            request_id="request-a-2",
            session_id="session-a",
            original_index=0,
            input_ids=[1, 2, 3, 4, 9, 10],
        ),
        BatchRequestContext(
            request_id="request-b-2",
            session_id="session-b",
            original_index=1,
            input_ids=[5, 6, 7, 8, 11, 12],
        ),
    ]

    reuse_a = resolve_cache_reuse(
        cache_manager.get(contexts[0].session_id),
        contexts[0].input_ids,
    )
    reuse_b = resolve_cache_reuse(
        cache_manager.get(contexts[1].session_id),
        contexts[1].input_ids,
    )

    assert reuse_a.reused_token_count == 4
    assert reuse_b.reused_token_count == 4
    assert reuse_a.input_ids == [9, 10]
    assert reuse_b.input_ids == [11, 12]

    prepared = prepare_batch(
        device,
        cache_manager,
        contexts,
    )

    assert prepared.position_offset == 4
    assert prepared.input_ids.shape == (2, 2)

    model.calls = 0
    serial_results = [
        run_generation(
            model,
            torch.tensor(
                [reuse_a.input_ids],
                dtype=torch.long,
                device=device,
            ),
            max_new_tokens=3,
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
            max_new_tokens=3,
            eos_id=None,
            past_kv=reuse_b.past_kv,
            position_offset=reuse_b.position_offset,
        ),
    ]
    serial_forward_calls = model.calls

    model.calls = 0
    batch_result = execute_batch(
        model,
        prepared,
        max_new_tokens=3,
        eos_id=None,
    )
    batch_forward_calls = model.calls

    assert serial_forward_calls == 6
    assert batch_forward_calls == 3

    compare_request(
        "A",
        batch_result.requests[0],
        serial_results[0],
    )
    compare_request(
        "B",
        batch_result.requests[1],
        serial_results[1],
    )

    commit_batch_results(
        cache_manager,
        contexts,
        batch_result,
    )

    for context, serial_result in zip(
        contexts,
        serial_results,
    ):
        entry = cache_manager.get(context.session_id)

        assert entry.token_ids == tuple(
            context.input_ids
            + serial_result.generated_token_ids
        )
        assert entry.cached_token_count == 8
        assert len(entry.token_ids) == 9

        for layer in entry.past_kv:
            for tensor in layer:
                assert tensor.shape[0] == 1

        print(
            f"{context.session_id}_saved_token_ids="
            f"{len(entry.token_ids)}"
        )
        print(
            f"{context.session_id}_cached_token_count="
            f"{entry.cached_token_count}"
        )


    print(f"serial_forward_calls={serial_forward_calls}")
    print(f"batch_forward_calls={batch_forward_calls}")
    print("Cross-session cached B=2 matches serial generation")


if __name__ == "__main__":
    main()
