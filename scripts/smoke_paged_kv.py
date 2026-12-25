import torch

from smoke_continuous_worker import (
    MODEL_DIR,
    CountingModel,
    compare_past,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import sample_next
from squid_serving.block_manager import BlockManager
from squid_serving.paged_kv import PagedKVStore
from squid_serving.runtime import run_generation


def run_paged_generation(
    model,
    input_ids,
    max_new_tokens,
):
    manager = BlockManager(
        num_blocks=4,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    generated_token_ids = []

    with torch.no_grad():
        logits, past_kv = model(
            input_ids,
            past_kv=None,
            use_cache=True,
            position_offset=0,
        )
        store.write_sequence("A", past_kv)

        num_computed_tokens = input_ids.shape[1]

        for _ in range(max_new_tokens):
            next_token = sample_next(
                logits[:, -1, :],
                temperature=0.0,
            )
            generated_token_ids.append(
                next_token.item()
            )

            if (
                len(generated_token_ids)
                >= max_new_tokens
            ):
                break

            old_length = store.valid_token_count("A")
            old_past = store.read_sequence("A")

            logits, past_kv = model(
                next_token,
                past_kv=old_past,
                use_cache=True,
                position_offset=old_length,
            )

            returned_length = past_kv[0][0].shape[2]
            expected_length = old_length + 1
            if returned_length != expected_length:
                raise AssertionError(
                    "模型返回 KV 长度不符合增量预期："
                    f"{returned_length} != "
                    f"{expected_length}"
                )

            store.append_full_sequence("A", past_kv)
            num_computed_tokens += 1

    return (
        generated_token_ids,
        num_computed_tokens,
        store,
    )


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
    max_new_tokens = 3

    model.calls = 0
    baseline = run_generation(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_id=None,
    )
    baseline_calls = model.calls

    model.calls = 0
    (
        paged_generated,
        paged_computed,
        store,
    ) = run_paged_generation(
        model,
        input_ids,
        max_new_tokens,
    )
    paged_calls = model.calls

    assert paged_generated == (
        baseline.generated_token_ids
    )
    assert paged_computed == (
        baseline.num_computed_tokens
    )
    assert paged_computed == 7

    assert baseline_calls == 3
    assert paged_calls == baseline_calls

    assert store.valid_token_count("A") == 7
    assert store.manager.block_table("A") == (
        0,
        1,
        2,
        3,
    )
    assert store.manager.token_capacity("A") == 8
    assert store.internal_fragmentation("A") == 1

    restored = store.read_sequence("A")
    max_kv_diff = compare_past(
        restored,
        baseline.past_kv,
        0,
    )

    print(
        "baseline_generated="
        f"{baseline.generated_token_ids}"
    )
    print(f"paged_generated={paged_generated}")
    print(f"baseline_calls={baseline_calls}")
    print(f"paged_calls={paged_calls}")
    print(f"num_computed_tokens={paged_computed}")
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
    assert freed == (0, 1, 2, 3)
    assert store.manager.free_block_count == 4

    print("Real Qwen Paged KV matches serial baseline")


if __name__ == "__main__":
    main()
