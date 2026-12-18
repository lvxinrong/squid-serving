import pytest
import torch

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


class TensorFakeModel:
    def __init__(self):
        self.calls = 0

    def __call__(
        self,
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offset=0,
    ):
        assert use_cache is True

        self.calls += 1
        batch_size = input_ids.shape[0]
        logits = torch.zeros(batch_size, 1, 16)

        for row in range(batch_size):
            next_id = (input_ids[row, -1].item() + 1) % 16
            logits[row, 0, next_id] = 1.0

        computed = position_offset + input_ids.shape[1]
        key = torch.full(
            (batch_size, 1, computed, 1),
            float(computed),
        )
        value = torch.full(
            (batch_size, 1, computed, 1),
            float(computed + 1),
        )

        return logits, [(key, value)]


def test_prepare_execute_commit_cached_batch():
    device = torch.device("cpu")
    model = TensorFakeModel()
    cache_manager = InMemoryKVCacheManager()

    prompt_a = torch.tensor([[1, 2, 3]])
    prompt_b = torch.tensor([[5, 6, 7]])
    _, past_a = model(prompt_a, use_cache=True)
    _, past_b = model(prompt_b, use_cache=True)

    cache_manager.save(
        "session-a",
        SessionCacheEntry(
            token_ids=(1, 2, 3),
            past_kv=past_a,
            cached_token_count=3,
        ),
    )
    cache_manager.save(
        "session-b",
        SessionCacheEntry(
            token_ids=(5, 6, 7),
            past_kv=past_b,
            cached_token_count=3,
        ),
    )

    contexts = [
        BatchRequestContext(
            request_id="request-a-2",
            session_id="session-a",
            original_index=0,
            input_ids=[1, 2, 3, 9],
        ),
        BatchRequestContext(
            request_id="request-b-2",
            session_id="session-b",
            original_index=1,
            input_ids=[5, 6, 7, 8],
        ),
    ]

    prepared = prepare_batch(
        device,
        cache_manager,
        contexts,
    )

    assert prepared.input_ids.shape == (2, 1)
    assert prepared.position_offset == 3
    assert prepared.initial_past_kv[0][0].shape == (2, 1, 3, 1)

    model.calls = 0
    result = execute_batch(
        model,
        prepared,
        max_new_tokens=2,
    )

    assert model.calls == 2
    assert result.requests[0].generated_token_ids == [10, 11]
    assert result.requests[1].generated_token_ids == [9, 10]

    assert result.requests[0].num_computed_tokens == 5
    assert result.requests[1].num_computed_tokens == 5

    assert cache_manager.get("session-a").cached_token_count == 3
    assert cache_manager.get("session-b").cached_token_count == 3

    commit_batch_results(
        cache_manager,
        contexts,
        result,
    )

    entry_a = cache_manager.get("session-a")
    entry_b = cache_manager.get("session-b")

    assert entry_a.token_ids == (1, 2, 3, 9, 10, 11)
    assert entry_b.token_ids == (5, 6, 7, 8, 9, 10)

    for entry in (entry_a, entry_b):
        assert entry.cached_token_count == 5

        for layer in entry.past_kv:
            for tensor in layer:
                assert tensor.shape[0] == 1


def test_prepare_execute_commit_without_cache():
    device = torch.device("cpu")
    model = TensorFakeModel()
    cache_manager = InMemoryKVCacheManager()
    contexts = [
        BatchRequestContext(
            request_id="request-a",
            session_id="session-a",
            original_index=0,
            input_ids=[1, 2, 3],
        ),
    ]

    prepared = prepare_batch(
        device,
        cache_manager,
        contexts,
    )

    assert prepared.initial_past_kv is None
    assert prepared.position_offset == 0

    result = execute_batch(
        model,
        prepared,
        max_new_tokens=2,
    )

    assert result.requests[0].generated_token_ids == [4, 5]
    assert result.requests[0].num_computed_tokens == 4

    commit_batch_results(
        cache_manager,
        contexts,
        result,
    )

    entry = cache_manager.get("session-a")
    assert entry.token_ids == (1, 2, 3, 4, 5)
    assert entry.cached_token_count == 4

def test_prepare_batch_rejects_mismatched_position_offsets():
    device = torch.device("cpu")
    model = TensorFakeModel()
    cache_manager = InMemoryKVCacheManager()

    _, past_a = model(
        torch.tensor([[1, 2]]),
        use_cache=True,
    )
    _, past_b = model(
        torch.tensor([[5, 6, 7]]),
        use_cache=True,
    )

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
            token_ids=(5, 6, 7),
            past_kv=past_b,
            cached_token_count=3,
        ),
    )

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
            input_ids=[5, 6, 7, 8],
        ),
    ]

    with pytest.raises(
        ValueError,
        match="相同 position_offset",
    ):
        prepare_batch(
            device,
            cache_manager,
            contexts,
        )


def test_prepare_batch_rejects_mixed_cache_states():
    device = torch.device("cpu")
    model = TensorFakeModel()
    cache_manager = InMemoryKVCacheManager()

    _, past_a = model(
        torch.tensor([[1, 2]]),
        use_cache=True,
    )

    cache_manager.save(
        "session-a",
        SessionCacheEntry(
            token_ids=(),
            past_kv=past_a,
            cached_token_count=0,
        ),
    )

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
            input_ids=[5, 6],
        ),
    ]

    with pytest.raises(
        ValueError,
        match="混合组批",
    ):
        prepare_batch(
            device,
            cache_manager,
            contexts,
        )
