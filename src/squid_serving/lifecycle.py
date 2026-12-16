import time
from threading import Lock

from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
)
from squid_serving.memory import MemoryBudgetManager


class TTLCacheLifecycle:
    def __init__(
        self,
        kv_cache_manager: InMemoryKVCacheManager,
        memory_budget: MemoryBudgetManager,
        ttl_seconds: float,
        clock=time.monotonic,
    ):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0")

        self.kv_cache_manager = kv_cache_manager
        self.memory_budget = memory_budget
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._last_used = {}
        self._lock = Lock()

    def save(
        self,
        session_id: str,
        entry: SessionCacheEntry,
    ):
        with self._lock:
            self.kv_cache_manager.save(session_id, entry)
            self._last_used[session_id] = self._clock()

    def get(self, session_id: str):
        with self._lock:
            self._evict_expired_locked()
            entry = self.kv_cache_manager.get(session_id)

            if entry is not None:
                self._last_used[session_id] = self._clock()

            return entry

    def delete(self, session_id: str) -> int:
        with self._lock:
            return self._delete_locked(session_id)

    def evict_expired(self) -> list[str]:
        with self._lock:
            return self._evict_expired_locked()

    def _evict_expired_locked(self) -> list[str]:
        now = self._clock()
        expired = [
            session_id
            for session_id, last_used in self._last_used.items()
            if now - last_used >= self.ttl_seconds
        ]

        for session_id in expired:
            self._delete_locked(session_id)

        return expired

    def _delete_locked(self, session_id: str) -> int:
        self._last_used.pop(session_id, None)
        self.kv_cache_manager.delete(session_id)
        return self.memory_budget.release_session(session_id)


    def last_used(self, session_id: str) -> float | None:
        with self._lock:
            return self._last_used.get(session_id)
