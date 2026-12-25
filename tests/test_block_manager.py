import pytest

from squid_serving.block_manager import (
    BlockManager,
    BlockPoolExhausted,
)


def test_capacity_allocation_is_atomic_and_release_is_idempotent():
    manager = BlockManager(
        num_blocks=3,
        block_size=4,
    )
    manager.create_sequence("A")

    assert manager.ensure_capacity("A", 10) == (0, 1, 2)
    assert manager.block_table("A") == (0, 1, 2)
    assert manager.token_capacity("A") == 12
    assert manager.free_block_count == 0

    # 重复确保相同容量，不重复分配。
    assert manager.ensure_capacity("A", 10) == ()

    # 需要第 4 块但池已空，失败不能改变旧 BlockTable。
    with pytest.raises(BlockPoolExhausted):
        manager.ensure_capacity("A", 13)

    assert manager.block_table("A") == (0, 1, 2)
    assert manager.free_block_count == 0

    assert manager.release_sequence("A") == (0, 1, 2)
    assert manager.free_block_count == 3

    # 整条序列的清理允许重复调用，但不会双重释放。
    assert manager.release_sequence("A") == ()
    assert manager.free_block_count == 3

    manager.create_sequence("B")
    assert manager.ensure_capacity("B", 1) == (0,)
    assert manager.block_table("B") == (0,)


def test_reference_count_prevents_shared_block_from_being_freed():
    manager = BlockManager(
        num_blocks=1,
        block_size=4,
    )
    manager.create_sequence("A")
    manager.ensure_capacity("A", 1)

    with pytest.raises(RuntimeError):
        manager.release_block(0)

    assert manager.ref_count(0) == 1
    assert manager.block_table("A") == (0,)

    # 模拟未来另一个前缀引用共享该块。
    manager.retain_block(0)
    assert manager.ref_count(0) == 2

    # A 释放后仍有其他引用，物理块不能进入 Free List。
    assert manager.release_sequence("A") == ()
    assert manager.ref_count(0) == 1
    assert manager.free_block_count == 0

    assert manager.release_block(0) is True
    assert manager.ref_count(0) == 0
    assert manager.free_block_count == 1

    with pytest.raises(RuntimeError):
        manager.release_block(0)
