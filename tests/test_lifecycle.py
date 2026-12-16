from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
)
from squid_serving.lifecycle import TTLCacheLifecycle
from squid_serving.memory import MemoryBudgetManager
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)


def make_entry() -> SessionCacheEntry:
    return SessionCacheEntry(
        token_ids=(1, 2, 3),
        past_kv=object(),
        cached_token_count=3,
    )


def test_expired_entry_is_evicted_and_budget_released():
    now = [0.0]
    budget = MemoryBudgetManager(100)
    lifecycle = TTLCacheLifecycle(
        InMemoryKVCacheManager(),
        budget,
        ttl_seconds=10,
        clock=lambda: now[0],
    )
    entry = make_entry()

    lifecycle.save("session-a", entry)

    with budget.reservation(50) as reservation:
        budget.commit_session("session-a", 50, reservation)

    now[0] = 9
    assert lifecycle.get("session-a") is entry

    now[0] = 19
    assert lifecycle.evict_expired() == ["session-a"]

    assert lifecycle.get("session-a") is None
    assert budget.available_bytes == 100
    assert lifecycle.last_used("session-a") is None


def test_get_refreshes_last_used_time():
    now = [0.0]
    lifecycle = TTLCacheLifecycle(
        InMemoryKVCacheManager(),
        MemoryBudgetManager(100),
        ttl_seconds=10,
        clock=lambda: now[0],
    )
    entry = make_entry()

    lifecycle.save("session-a", entry)

    now[0] = 5
    assert lifecycle.get("session-a") is entry
    assert lifecycle.last_used("session-a") == 5

    now[0] = 14
    assert lifecycle.get("session-a") is entry

    now[0] = 24
    assert lifecycle.get("session-a") is None


def test_delete_only_removes_cache_not_session_history():
    now = [0.0]
    session_manager = SessionManager(InMemorySessionStore())
    turn = session_manager.prepare_turn(None, "hello")
    session_manager.commit_turn(turn, "world")

    budget = MemoryBudgetManager(100)
    lifecycle = TTLCacheLifecycle(
        InMemoryKVCacheManager(),
        budget,
        ttl_seconds=10,
        clock=lambda: now[0],
    )
    lifecycle.save(turn.session.session_id, make_entry())

    with budget.reservation(50) as reservation:
        budget.commit_session(
            turn.session.session_id,
            50,
            reservation,
        )

    lifecycle.delete(turn.session.session_id)

    history = session_manager.store.get(
        turn.session.session_id
    ).messages

    assert history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    assert budget.available_bytes == 100
