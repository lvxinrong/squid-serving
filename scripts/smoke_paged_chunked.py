import torch

from smoke_continuous_worker import (
    MODEL_DIR,
    CountingModel,
    compare_past,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import sample_next
from squid_serving.batch_step import (
    start_chunked_batch_step,
)
from squid_serving.batch_types import (
    BatchRequestContext,
)
from squid_serving.block_manager import BlockManager
from squid_serving.paged_kv import PagedKVStore


def run_paged_prefill(
    model,
    input_ids,
    chunk_size,
):
    manager = BlockManager(
        num_blocks=3,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    with torch.no_grad():
        for start in range(
            0,
            input_ids.shape[1],
            chunk_size,
        ):
            chunk = input_ids[
                :,
                start:start + chunk_size,
            ]
            old_length = store.valid_token_count("A")
            old_past = (
                store.read_sequence("A")
                if old_length > 0
                else None
            )

            logits, returned_past = model(
                chunk,
                past_kv=old_past,
                use_cache=True,
                position_offset=old_length,
            )

            returned_length = (
                returned_past[0][0].shape[2]
            )
            expected_length = (
                old_length + chunk.shape[1]
            )
            if returned_length != expected_length:
                raise AssertionError(
                    "模型返回 KV 长度不符合预期："
                    f"{returned_length} != "
                    f"{expected_length}"
                )

            if old_length == 0:
                store.write_sequence(
                    "A",
                    returned_past,
                )
            else:
                store.append_full_sequence(
                    "A",
                    returned_past,
                )

        next_token = sample_next(
            logits[:, -1, :],
            temperature=0.0,
        )

    return next_token.item(), store


def main():
    device = torch.device("cpu")
    model = CountingModel(
        load_qwen3_dir(
            MODEL_DIR,
            context_size=256,
            device=device,
        ).eval()
    )

    input_ids = torch.tensor(
        [[13, 14, 15, 16, 17]],
        dtype=torch.long,
        device=device,
    )
    context = BatchRequestContext(
        request_id="paged-chunked",
        session_id="paged-chunked-session",
        original_index=0,
        input_ids=input_ids[0].tolist(),
    )

    model.calls = 0
    baseline_state = start_chunked_batch_step(
        model,
        context,
        input_ids,
        chunk_size=2,
    )
    baseline_calls = model.calls

    model.calls = 0
    paged_token, store = run_paged_prefill(
        model,
        input_ids,
        chunk_size=2,
    )
    paged_calls = model.calls

    baseline_generated = list(
        baseline_state.results[0]
        .generated_token_ids
    )

    assert [paged_token] == baseline_generated
    assert baseline_calls == 3
    assert paged_calls == baseline_calls

    baseline_result = baseline_state.results[0]
    assert baseline_result.num_computed_tokens == 5
    assert store.valid_token_count("A") == 5

    assert store.manager.block_table("A") == (
        0,
        1,
        2,
    )
    assert store.manager.token_capacity("A") == 6
    assert store.internal_fragmentation("A") == 1

    restored = store.read_sequence("A")
    max_kv_diff = compare_past(
        restored,
        baseline_state.past_kv,
        0,
    )

    print(f"baseline_generated={baseline_generated}")
    print(f"paged_generated={[paged_token]}")
    print(f"baseline_calls={baseline_calls}")
    print(f"paged_calls={paged_calls}")
    print(
        "num_computed_tokens="
        f"{store.valid_token_count('A')}"
    )
    print(f"max_kv_diff={max_kv_diff}")
    print(
        "block_table="
        f"{store.manager.block_table('A')}"
    )
    print(
        "internal_fragmentation="
        f"{store.internal_fragmentation('A')}"
    )

    freed = store.release_sequence("A")
    assert freed == (0, 1, 2)
    assert store.manager.free_block_count == 3

    print(
        "Real Qwen chunked prefill matches "
        "the Paged KV baseline"
    )


if __name__ == "__main__":
    main()
