from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)


def test_two_sessions_keep_history_and_cache_isolated():
    manager = SessionManager(InMemorySessionStore())
    cache_manager = InMemoryKVCacheManager()

    turn_a = manager.prepare_turn(None, "A 的第一句")
    manager.commit_turn(turn_a, "A 的回答")

    turn_b = manager.prepare_turn(None, "B 的第一句")
    manager.commit_turn(turn_b, "B 的回答")

    next_a = manager.prepare_turn(
        turn_a.session.session_id,
        "A 的第二句",
    )
    next_b = manager.prepare_turn(
        turn_b.session.session_id,
        "B 的第二句",
    )

    assert next_a.messages == [
        {"role": "user", "content": "A 的第一句"},
        {"role": "assistant", "content": "A 的回答"},
        {"role": "user", "content": "A 的第二句"},
    ]
    assert next_b.messages == [
        {"role": "user", "content": "B 的第一句"},
        {"role": "assistant", "content": "B 的回答"},
        {"role": "user", "content": "B 的第二句"},
    ]

    past_a = object()
    past_b = object()

    cache_manager.save(
        turn_a.session.session_id,
        SessionCacheEntry(
            token_ids=(1, 2, 3),
            past_kv=past_a,
            cached_token_count=3,
        ),
    )
    cache_manager.save(
        turn_b.session.session_id,
        SessionCacheEntry(
            token_ids=(1, 2, 3),
            past_kv=past_b,
            cached_token_count=3,
        ),
    )

    reuse_a = resolve_cache_reuse(
        cache_manager.get(turn_a.session.session_id),
        [1, 2, 3, 4],
    )
    reuse_b = resolve_cache_reuse(
        cache_manager.get(turn_b.session.session_id),
        [1, 2, 3, 4],
    )

    assert reuse_a.past_kv is past_a
    assert reuse_b.past_kv is past_b
    assert reuse_a.past_kv is not reuse_b.past_kv


def test_other_sessions_cache_cannot_be_reused():
    cache_manager = InMemoryKVCacheManager()

    cache_manager.save(
        "session-a",
        SessionCacheEntry(
            token_ids=(1, 2, 3, 4),
            past_kv=object(),
            cached_token_count=4,
        ),
    )

    reuse = resolve_cache_reuse(
        cache_manager.get("session-a"),
        [9, 8, 7, 6],
    )

    assert reuse.input_ids == [9, 8, 7, 6]
    assert reuse.past_kv is None
    assert reuse.position_offset == 0
    assert reuse.reused_token_count == 0
