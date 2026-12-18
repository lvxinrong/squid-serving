from dataclasses import dataclass
from typing import Any
from typing import Protocol

@dataclass(frozen=True)
# kv cache 的包装类
# token_ids
# past_kv 保留的kv cache
# cached_token_count 已记录的cache token 数量
# SessionCacheEntry 按 Session 保存的缓存快照
class SessionCacheEntry:
    token_ids: tuple[int, ...]
    past_kv: Any
    cached_token_count: int

@dataclass(frozen=True)
# input_ids：本轮实际需要送入模型计算的增量 Token IDs
# past_kv：可以复用的旧 KV
# position_offset：本次 input_ids 在完整序列中的起始位置
# reused_token_count：本次跳过了多少重复计算，主要用于统计与结果返回
# CacheReuse 本次推理前计算出的复用方案
class CacheReuse:
    input_ids: list[int] # 本轮真正需要计算的增量 Token
    past_kv: Any # 历史 kv cache
    position_offset: int # 这次传入的 Token，应该从完整序列的哪个位置开始计算。
    reused_token_count: int # 复用的token数量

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

"""
最后一个 Token 是否需要 KV，不取决于它是 EOS 还是普通 Token，而取决于下一轮实际输入是否包含它。当前统一选择延迟到下一轮需要时再补算。
当前生成循序的架构选择:
    采样 next_token
    → 加入 generated_token_ids
    → yield 输出
    → 如果 EOS，结束
    → 如果达到长度上限，结束
    → 否则，才把 next_token 送入下一次 Forward，进入 KV
所以有两种情况：
    EOS 结束：最后的 EOS Token 没有进入 KV。
    长度上限结束：最后一个普通 Token 同样没有进入 KV，因为不再为它额外执行一次 Forward。
"""
def resolve_cache_reuse(
    entry: SessionCacheEntry | None,
    full_input_ids: list[int],
) -> CacheReuse:
    # 当前生成器不支持空输入，所以这里直接拒绝
    if not full_input_ids:
        raise ValueError("full_input_ids 不能为空")
    # 先构建如果kv cache不存在的情况 比如已经被回收了，就 past_kv = None
    # fallback 不只用于“KV 不存在或已回收”，后面的元数据不合法、Token 前缀不一致等情况也会使用它。
    fallback = CacheReuse(
        input_ids=list(full_input_ids),
        past_kv=None,
        position_offset=0,
        reused_token_count=0,
    )
    # SessionCacheEntry == null || SessionCacheEntry.past_kv == null
    if entry is None or entry.past_kv is None:
        return fallback
    # kv cache 的 token count
    # 也就是已经缓存的 token数量 等价于 past_kv[i][j].shape[2]
    cached_count = entry.cached_token_count
    # 如果已缓存的num_tokens <= 0 就返回 fallback 全量计算就好
    if cached_count <= 0:
        return fallback
    # 如果 cached_count > len(entry_token_ids) 这里什么意思？会出现这种情况
    # 正常应该满足 cached_token_count <= len(entry.token_ids) 验证：cached_count 能不能安全地作为当前输入的前缀长度
    if cached_count > len(entry.token_ids):
        return fallback
    # 这里也不理解 为什么 > len(full_input_ids)
    # 旧 KV 比本轮完整输入还长，只能证明旧 KV 不能作为本轮输入的前缀
    if cached_count > len(full_input_ids):
        return fallback
    # cached的前缀token_ids 有哪些，所以是从 entry 也就是SessionCacheEntry查询出来的token_ids 取 0 - (cached_count-1)
    cached_prefix = entry.token_ids[:cached_count]
    # 本轮请求的前缀 也就是 full_input_ids的 0 - (cached_count-1)
    current_prefix = tuple(full_input_ids[:cached_count])
    # 检查 cached_prefix和current_prefix是否相同，不相同则说明本次cache的不能复用，走全量
    if cached_prefix != current_prefix:
        return fallback
    # 完整输入中，尚未被旧 KV 覆盖的尾部 Token
    # 因为 cached_token_count 可能小于 entry.token_ids 的长度：上一轮最后一个采样 Token 已经写入逻辑序列，但尚未进入 KV。
    delta_input_ids = full_input_ids[cached_count:]

    if not delta_input_ids:
        raise ValueError("本轮没有需要计算的新增 Token")
    # 返回 本次推理前计算出的复用方案
    return CacheReuse(
        input_ids=delta_input_ids,
        past_kv=entry.past_kv,
        position_offset=cached_count,
        reused_token_count=cached_count,
    )