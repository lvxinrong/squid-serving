from dataclasses import dataclass
from typing import Any
from typing import Protocol

@dataclass(frozen=True)
class SessionCacheEntry:
    token_ids: tuple[int, ...]
    past_kv: Any
    cached_token_count: int

@dataclass(frozen=True)
class CacheReuse:
    input_ids: list[int]
    past_kv: Any
    position_offset: int
    reused_token_count: int

class CacheManager(Protocol):
    def get(self, session_id: str):
        ...

    def save(
        self,
        session_id: str,
        entry: SessionCacheEntry,
    ):
        ...

    def delete(self, session_id: str):
        ...


class InMemoryKVCacheManager:
    def __init__(self):
        self._entries = {}

    def get(self, session_id: str) -> SessionCacheEntry | None:
        return self._entries.get(session_id)

    def save(
        self,
        session_id: str,
        entry: SessionCacheEntry,
    ):
        self._entries[session_id] = entry

    def delete(self, session_id: str) -> SessionCacheEntry | None:
        return self._entries.pop(session_id, None)


def resolve_cache_reuse(
    entry: SessionCacheEntry | None,
    full_input_ids: list[int],
) -> CacheReuse:
    if not full_input_ids:
        raise ValueError("full_input_ids 不能为空")

    fallback = CacheReuse(
        input_ids=list(full_input_ids),
        past_kv=None,
        position_offset=0,
        reused_token_count=0,
    )

    if entry is None or entry.past_kv is None:
        return fallback

    cached_count = entry.cached_token_count

    if cached_count <= 0:
        return fallback
    if cached_count > len(entry.token_ids):
        return fallback
    if cached_count > len(full_input_ids):
        return fallback

    cached_prefix = entry.token_ids[:cached_count]
    current_prefix = tuple(full_input_ids[:cached_count])

    if cached_prefix != current_prefix:
        return fallback

    delta_input_ids = full_input_ids[cached_count:]

    if not delta_input_ids:
        raise ValueError("本轮没有需要计算的新增 Token")

    return CacheReuse(
        input_ids=delta_input_ids,
        past_kv=entry.past_kv,
        position_offset=cached_count,
        reused_token_count=cached_count,
    )