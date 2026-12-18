import torch
import pytest
from squid_serving.batch_runtime import (
    _take_batch_row,
    stack_past_kv,
)
from squid_serving.batch_types import BatchRequestContext
from squid_serving.cache import SessionCacheEntry

def make_entry(token_ids, key_value):
    key = torch.full(
        (1, 1, len(token_ids), 2),
        float(key_value),
    )
    value = torch.full(
        (1, 1, len(token_ids), 2),
        float(key_value + 1),
    )

    return SessionCacheEntry(
        token_ids=token_ids,
        past_kv=[(key, value)],
        cached_token_count=len(token_ids),
    )


def test_stack_and_split_past_kv_by_original_index():
    contexts = [
        BatchRequestContext(
            request_id="request-a",
            session_id="session-a",
            original_index=0,
            input_ids=[1, 2],
        ),
        BatchRequestContext(
            request_id="request-b",
            session_id="session-b",
            original_index=1,
            input_ids=[3, 4],
        ),
    ]

    entry_a = make_entry((1, 2), 10)
    entry_b = make_entry((3, 4), 20)

    stacked = stack_past_kv([entry_a, entry_b])

    stacked_key = stacked[0][0]
    stacked_value = stacked[0][1]

    assert stacked_key.shape == (2, 1, 2, 2)
    assert stacked_value.shape == (2, 1, 2, 2)

    restored_a = _take_batch_row(
        stacked,
        contexts[0].original_index,
    )
    restored_b = _take_batch_row(
        stacked,
        contexts[1].original_index,
    )

    for restored, expected in (
        (restored_a, entry_a.past_kv),
        (restored_b, entry_b.past_kv),
    ):
        for restored_layer, expected_layer in zip(
            restored,
            expected,
        ):
            for restored_tensor, expected_tensor in zip(
                restored_layer,
                expected_layer,
            ):
                assert torch.equal(
                    restored_tensor,
                    expected_tensor,
                )


def test_stack_past_kv_rejects_mismatched_cache_lengths():
    entry_a = make_entry((1, 2), 10)
    entry_b = make_entry((3, 4, 5), 20)

    with pytest.raises(
        ValueError,
        match="张量形状必须一致",
    ):
        stack_past_kv([entry_a, entry_b])