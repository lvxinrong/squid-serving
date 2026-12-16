from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)


def test_missing_cache_returns_full_input():
    reuse = resolve_cache_reuse(
        None,
        [1, 2, 3],
    )

    assert reuse.input_ids == [1, 2, 3]
    assert reuse.past_kv is None
    assert reuse.position_offset == 0
    assert reuse.reused_token_count == 0


def test_reuse_only_computed_prefix():
    past_kv = object()
    entry = SessionCacheEntry(
        token_ids=(1, 2, 3, 4, 15),
        past_kv=past_kv,
        cached_token_count=4,
    )

    reuse = resolve_cache_reuse(
        entry,
        [1, 2, 3, 4, 15, 7, 8],
    )

    # Token 15 已在历史 IDs 中，但尚未进入 KV，必须补算
    assert reuse.input_ids == [15, 7, 8]
    assert reuse.past_kv is past_kv
    assert reuse.position_offset == 4
    assert reuse.reused_token_count == 4


def test_prefix_mismatch_falls_back_to_full_input():
    entry = SessionCacheEntry(
        token_ids=(1, 2, 3, 4, 5, 6),
        past_kv=object(),
        cached_token_count=6,
    )

    reuse = resolve_cache_reuse(
        entry,
        [1, 2, 3, 9, 5, 6, 7, 8],
    )

    assert reuse.input_ids == [1, 2, 3, 9, 5, 6, 7, 8]
    assert reuse.past_kv is None
    assert reuse.position_offset == 0
    assert reuse.reused_token_count == 0


def test_cache_manager_keeps_entry_reference():
    manager = InMemoryKVCacheManager()
    entry = SessionCacheEntry(
        token_ids=(1, 2, 3),
        past_kv=object(),
        cached_token_count=3,
    )

    manager.save("session-a", entry)

    assert manager.get("session-a") is entry
    assert manager.get("missing") is None


def test_delete_removes_cache_entry():
    manager = InMemoryKVCacheManager()
    entry = SessionCacheEntry(
        token_ids=(1, 2, 3),
        past_kv=object(),
        cached_token_count=3,
    )

    manager.save("session-a", entry)

    assert manager.delete("session-a") is entry
    assert manager.get("session-a") is None
    assert manager.delete("session-a") is None
