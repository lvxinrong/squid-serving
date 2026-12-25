import pytest
import torch

from squid_serving.block_manager import (
    BlockManager,
    BlockPoolExhausted,
)
from squid_serving.paged_kv import PagedKVStore


def make_past(token_count: int, offset: int = 0):
    key = (
        torch.arange(2 * token_count * 3)
        .reshape(1, 2, token_count, 3)
        .float()
        + offset
    )
    value = key + 100
    return [(key, value)]


def test_paged_kv_preserves_order_and_hides_unused_tail_slots():
    manager = BlockManager(
        num_blocks=3,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    past_kv = make_past(5)
    original_key = past_kv[0][0].clone()
    original_value = past_kv[0][1].clone()

    store.write_sequence("A", past_kv)

    assert manager.block_table("A") == (0, 1, 2)
    assert store.valid_token_count("A") == 5
    assert manager.token_capacity("A") == 6
    assert store.internal_fragmentation("A") == 1

    # 修改原输入，物理块中应保留此前复制的数据。
    past_kv[0][0].add_(1000)
    past_kv[0][1].add_(1000)

    restored = store.read_sequence("A")
    torch.testing.assert_close(restored[0][0], original_key)
    torch.testing.assert_close(restored[0][1], original_value)

    # 重写为较短序列，旧尾块和旧槽位不能被读出来。
    shorter = make_past(3, offset=50)
    store.write_sequence("A", shorter)

    restored_shorter = store.read_sequence("A")
    assert restored_shorter[0][0].shape[2] == 3
    torch.testing.assert_close(
        restored_shorter[0][0],
        shorter[0][0],
    )
    assert store.valid_token_count("A") == 3
    assert store.internal_fragmentation("A") == 3

    assert store.release_sequence("A") == (0, 1, 2)
    assert store.release_sequence("A") == ()
    assert manager.free_block_count == 3


def test_failed_growth_preserves_previous_kv():
    manager = BlockManager(
        num_blocks=1,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    original = make_past(2)
    store.write_sequence("A", original)

    with pytest.raises(BlockPoolExhausted):
        store.write_sequence("A", make_past(3))

    restored = store.read_sequence("A")
    torch.testing.assert_close(restored[0][0], original[0][0])
    torch.testing.assert_close(restored[0][1], original[0][1])
    assert store.valid_token_count("A") == 2


def test_append_writes_only_new_tokens_across_blocks():
    manager = BlockManager(
        num_blocks=3,
        block_size=4,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    original = make_past(6)
    store.write_sequence("A", original)

    original_block_zero = (
        store._storage[0][0][0].clone()
    )

    extra = make_past(5, offset=100)
    store.append_sequence("A", extra)

    assert manager.block_table("A") == (0, 1, 2)
    assert store.valid_token_count("A") == 11
    assert manager.token_capacity("A") == 12
    assert store.internal_fragmentation("A") == 1

    torch.testing.assert_close(
        store._storage[0][0][0],
        original_block_zero,
    )

    expected_key = torch.cat(
        [original[0][0], extra[0][0]],
        dim=2,
    )
    expected_value = torch.cat(
        [original[0][1], extra[0][1]],
        dim=2,
    )

    restored = store.read_sequence("A")
    torch.testing.assert_close(
        restored[0][0],
        expected_key,
    )
    torch.testing.assert_close(
        restored[0][1],
        expected_value,
    )


def test_failed_append_preserves_previous_kv():
    manager = BlockManager(
        num_blocks=1,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    original = make_past(2)
    store.write_sequence("A", original)

    with pytest.raises(BlockPoolExhausted):
        store.append_sequence(
            "A",
            make_past(1, offset=100),
        )

    assert manager.block_table("A") == (0,)
    assert store.valid_token_count("A") == 2
    assert manager.free_block_count == 0

    restored = store.read_sequence("A")
    torch.testing.assert_close(
        restored[0][0],
        original[0][0],
    )
    torch.testing.assert_close(
        restored[0][1],
        original[0][1],
    )


def test_append_full_sequence_slices_new_suffix():
    manager = BlockManager(
        num_blocks=3,
        block_size=4,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    original = make_past(6)
    store.write_sequence("A", original)

    extra = make_past(5, offset=100)
    full_past = [
        (
            torch.cat(
                [original[0][0], extra[0][0]],
                dim=2,
            ),
            torch.cat(
                [original[0][1], extra[0][1]],
                dim=2,
            ),
        )
    ]

    store.append_full_sequence("A", full_past)

    assert store.valid_token_count("A") == 11
    assert manager.block_table("A") == (0, 1, 2)
    assert store.internal_fragmentation("A") == 1

    restored = store.read_sequence("A")
    torch.testing.assert_close(
        restored[0][0],
        full_past[0][0],
    )
    torch.testing.assert_close(
        restored[0][1],
        full_past[0][1],
    )


def test_append_full_sequence_rejects_non_growth():
    manager = BlockManager(
        num_blocks=1,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")

    original = make_past(2)
    store.write_sequence("A", original)

    with pytest.raises(
        ValueError,
        match="没有新增 KV Token",
    ):
        store.append_full_sequence(
            "A",
            make_past(2, offset=100),
        )

    with pytest.raises(
        ValueError,
        match="完整 KV 长度不能小于已保存长度",
    ):
        store.append_full_sequence(
            "A",
            make_past(1),
        )

    assert store.valid_token_count("A") == 2
    restored = store.read_sequence("A")
    torch.testing.assert_close(
        restored[0][0],
        original[0][0],
    )
    torch.testing.assert_close(
        restored[0][1],
        original[0][1],
    )