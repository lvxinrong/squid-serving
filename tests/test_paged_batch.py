import torch

from squid_serving.block_manager import BlockManager
from squid_serving.paged_batch import (
    append_paged_batch_rows,
    gather_paged_batch,
)
from squid_serving.paged_kv import PagedKVStore
from squid_serving.batch_runtime import (
    BatchRequestResult,
)
from squid_serving.batch_step import (
    BatchStepState,
    decode_one_step,
)
from squid_serving.batch_types import (
    BatchRequestContext,
)
import pytest

from squid_serving.block_manager import (
    BlockPoolExhausted,
)


def make_past(token_count: int, offset: int = 0):
    key = (
        torch.arange(2 * token_count * 3)
        .reshape(1, 2, token_count, 3)
        .float()
        + offset
    )
    value = key + 100
    return [(key, value)]


def make_store():
    manager = BlockManager(
        num_blocks=5,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")
    store.create_sequence("B")

    past_a = make_past(2)
    past_b = make_past(5, offset=100)
    store.write_sequence("A", past_a)
    store.write_sequence("B", past_b)

    return store, past_a, past_b


def test_gather_paged_batch_adds_left_padding_and_mask():
    store, past_a, past_b = make_store()

    batch_past, history_mask = gather_paged_batch(
        store,
        ["A", "B"],
        device=torch.device("cpu"),
    )

    assert history_mask.tolist() == [
        [False, False, False, True, True],
        [True, True, True, True, True],
    ]

    expected_a = torch.cat([
        past_a[0][0].new_zeros((1, 2, 3, 3)),
        past_a[0][0],
    ], dim=2)

    torch.testing.assert_close(
        batch_past[0][0][0:1],
        expected_a,
    )
    torch.testing.assert_close(
        batch_past[0][0][1:2],
        past_b[0][0],
    )

    assert store.valid_token_count("A") == 2
    assert store.valid_token_count("B") == 5


def test_batch_rows_append_without_padding_and_regather():
    store, past_a, past_b = make_store()

    batch_past, history_mask = gather_paged_batch(
        store,
        ["A", "B"],
        device=torch.device("cpu"),
    )

    new_key = torch.tensor([
        [
            [[500.0, 501.0, 502.0]],
            [[510.0, 511.0, 512.0]],
        ],
        [
            [[600.0, 601.0, 602.0]],
            [[610.0, 611.0, 612.0]],
        ],
    ])
    assert new_key.shape == (2, 2, 1, 3)

    new_value = new_key + 100


    returned_past = [(
        torch.cat([
            batch_past[0][0],
            new_key,
        ], dim=2),
        torch.cat([
            batch_past[0][1],
            new_value,
        ], dim=2),
    )]

    append_paged_batch_rows(
        store,
        ["A", "B"],
        returned_past,
        actual_lengths=[3, 6],
    )

    assert store.valid_token_count("A") == 3
    assert store.valid_token_count("B") == 6

    restored_a = store.read_sequence("A")
    restored_b = store.read_sequence("B")

    expected_a = torch.cat([
        past_a[0][0],
        new_key[0:1],
    ], dim=2)
    expected_b = torch.cat([
        past_b[0][0],
        new_key[1:2],
    ], dim=2)

    torch.testing.assert_close(
        restored_a[0][0],
        expected_a,
    )
    torch.testing.assert_close(
        restored_b[0][0],
        expected_b,
    )

    next_batch, next_mask = gather_paged_batch(
        store,
        ["A", "B"],
        device=torch.device("cpu"),
    )

    assert next_mask.tolist() == [
        [
            False,
            False,
            False,
            True,
            True,
            True,
        ],
        [True, True, True, True, True, True],
    ]
    assert next_batch[0][0].shape == (2, 2, 6, 3)

    assert store.internal_fragmentation("A") == 1
    assert store.internal_fragmentation("B") == 0

    assert store.release_sequence("A") == (0, 4)
    assert store.release_sequence("B") == (1, 2, 3)
    assert store.manager.free_block_count == 5


def test_paged_decode_commits_eos_row_before_filtering():
    store, past_a, past_b = make_store()

    batch_past, history_mask = gather_paged_batch(
        store,
        ["A", "B"],
        device=torch.device("cpu"),
    )

    contexts = [
        BatchRequestContext(
            request_id="A",
            session_id="session-A",
            original_index=0,
            input_ids=[1, 2],
        ),
        BatchRequestContext(
            request_id="B",
            session_id="session-B",
            original_index=1,
            input_ids=[3, 4, 5, 6, 7],
        ),
    ]

    state = BatchStepState(
        contexts=contexts,
        active_indices=[0, 1],
        next_tokens=torch.tensor([[10], [20]]),
        past_kv=batch_past,
        position_offsets=[2, 5],
        history_mask=history_mask,
        results=[
            BatchRequestResult(
                generated_token_ids=[],
                past_kv=None,
                num_computed_tokens=2,
                finish_reason="length",
            ),
            BatchRequestResult(
                generated_token_ids=[],
                past_kv=None,
                num_computed_tokens=5,
                finish_reason="length",
            ),
        ],
    )

    def fake_model(
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offsets=None,
        history_mask=None,
    ):
        assert use_cache is True
        assert position_offsets == [2, 5]
        assert past_kv[0][0].shape == (2, 2, 5, 3)
        assert history_mask.shape == (2, 5)

        new_key = input_ids.float()[
            :, None, :, None
        ].expand(-1, 2, -1, 3)
        new_value = new_key + 100

        returned_past = [(
            torch.cat([
                past_kv[0][0],
                new_key,
            ], dim=2),
            torch.cat([
                past_kv[0][1],
                new_value,
            ], dim=2),
        )]

        logits = torch.zeros(2, 1, 16)
        logits[0, 0, 15] = 1.0
        logits[1, 0, 7] = 1.0

        return logits, returned_past

    decode_one_step(
        fake_model,
        state,
        eos_id=15,
        paged_kv_store=store,
    )

    assert state.results[0].finish_reason == "eos"
    assert state.active_indices == [1]

    assert store.valid_token_count("A") == 3
    assert store.valid_token_count("B") == 6

    restored_a = store.read_sequence("A")
    restored_b = store.read_sequence("B")

    torch.testing.assert_close(
        restored_a[0][0][:, :, :2, :],
        past_a[0][0],
    )
    torch.testing.assert_close(
        restored_b[0][0][:, :, :5, :],
        past_b[0][0],
    )

    torch.testing.assert_close(
        restored_a[0][0][:, :, 2:3, :],
        torch.full((1, 2, 1, 3), 10.0),
    )
    torch.testing.assert_close(
        restored_b[0][0][:, :, 5:6, :],
        torch.full((1, 2, 1, 3), 20.0),
    )


def test_batch_append_capacity_failure_preserves_all_rows():
    manager = BlockManager(
        num_blocks=5,
        block_size=2,
    )
    store = PagedKVStore(manager)
    store.create_sequence("A")
    store.create_sequence("B")

    past_a = make_past(2)
    past_b = make_past(6, offset=100)
    store.write_sequence("A", past_a)
    store.write_sequence("B", past_b)

    batch_past, _ = gather_paged_batch(
        store,
        ["A", "B"],
        device=torch.device("cpu"),
    )

    new_key = torch.ones((2, 2, 1, 3))
    new_value = new_key + 100
    returned_past = [(
        torch.cat([
            batch_past[0][0],
            new_key,
        ], dim=2),
        torch.cat([
            batch_past[0][1],
            new_value,
        ], dim=2),
    )]

    assert manager.free_block_count == 1

    with pytest.raises(BlockPoolExhausted):
        append_paged_batch_rows(
            store,
            ["A", "B"],
            returned_past,
            actual_lengths=[3, 7],
        )

    assert store.valid_token_count("A") == 2
    assert store.valid_token_count("B") == 6
    assert manager.block_table("A") == (0,)
    assert manager.block_table("B") == (1, 2, 3)
    assert manager.free_block_count == 1

    restored_a = store.read_sequence("A")
    restored_b = store.read_sequence("B")
    torch.testing.assert_close(
        restored_a[0][0],
        past_a[0][0],
    )
    torch.testing.assert_close(
        restored_b[0][0],
        past_b[0][0],
    )
