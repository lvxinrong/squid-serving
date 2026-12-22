import torch

from squid_serving.batch_padding import pad_past_kv_left
from squid_serving.cache import SessionCacheEntry


def make_entry(token_ids, key_value):
    length = len(token_ids)
    key = torch.full(
        (1, 1, length, 2),
        float(key_value),
    )
    value = torch.full(
        (1, 1, length, 2),
        float(key_value + 1),
    )

    return SessionCacheEntry(
        token_ids=token_ids,
        past_kv=[(key, value)],
        cached_token_count=length,
    )


def test_left_pad_past_kv_preserves_values_and_mask():
    entry_a = make_entry((1, 2), 10)
    entry_b = make_entry((5, 6, 7, 8), 20)

    stacked, attention_mask = pad_past_kv_left(
        [entry_a, entry_b],
        device=torch.device("cpu"),
    )

    assert attention_mask.tolist() == [
        [False, False, True, True],
        [True, True, True, True],
    ]

    stacked_key = stacked[0][0]
    assert stacked_key.shape == (2, 1, 4, 2)

    assert torch.count_nonzero(
        stacked_key[0, 0, :2]
    ) == 0

    assert torch.equal(
        stacked_key[0, 0, 2:],
        entry_a.past_kv[0][0][0, 0],
    )
    assert torch.equal(
        stacked_key[1],
        entry_b.past_kv[0][0][0],
    )

    assert entry_a.cached_token_count == 2
    assert entry_b.cached_token_count == 4
