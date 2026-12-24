import time
from threading import Event, Lock, Thread
from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
)
from squid_serving.memory import MemoryBudgetManager

# kv cache manager 和 memory_budget 的包装类，增加TTL的能力
# TTLCacheLifecycle 包装 KVCacheManager，并联动 MemoryBudgetManager，为 KV Cache 增加闲置 TTL 生命周期管理。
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
        # 设置的过期时间
        self.ttl_seconds = ttl_seconds
        # 时钟器
        self._clock = clock
        # 记录最近使用过的session_id 用于统计超过 ttl的session
        self._last_used = {}
        self._lock = Lock()
        self._stop_sweeper = Event()
        self._sweeper_thread = None
        self.sweeper_error = None


    def start_sweeper(self, interval_seconds: float = 60.0):
        if interval_seconds <= 0:
            raise ValueError("巡检间隔必须大于 0")
        if self._sweeper_thread is not None:
            raise RuntimeError("TTL 巡检已经启动")

        self.sweeper_error = None
        self._stop_sweeper.clear()
        self._sweeper_thread = Thread(
            target=self._run_sweeper,
            args=(interval_seconds,),
            name="ttl-cache-sweeper",
            daemon=True,
        )
        self._sweeper_thread.start()

    def close(self):
        thread = self._sweeper_thread
        if thread is None:
            return

        self._stop_sweeper.set()
        thread.join()
        self._sweeper_thread = None

        if self.sweeper_error is not None:
            raise RuntimeError("TTL 巡检执行失败") from (
                self.sweeper_error
            )

    def _run_sweeper(self, interval_seconds: float):
        try:
            while not self._stop_sweeper.wait(
                interval_seconds
            ):
                self.evict_expired()
        except Exception as error:
            self.sweeper_error = error



    # 把kv cache的 save封装起来
    # 并记录当前save的时间
    # 每次成功保存 KV 后，重新计算这份缓存的闲置时间。
    def save(
        self,
        session_id: str,
        entry: SessionCacheEntry,
    ):
        # 锁则保证 CacheEntry 与 _last_used 的更新处于同一个生命周期保护边界内，避免其他线程在两者之间进行淘汰判断。
        with self._lock:
            self.kv_cache_manager.save(session_id, entry)
            self._last_used[session_id] = self._clock()

    # 获取session_id 对应的kv cache。
    # 并重新计时 因为 get 也算活跃
    # 先淘汰所有过期 KV
    # → 再读取本次 session_id 对应的 CacheEntry
    # → 如果存在，刷新它的 last_used
    # → 返回结果
    def get(self, session_id: str):
        with self._lock:
            # 读取目标缓存之前，先清理所有已经过期的 KV：
            # 那假设已经过期了，但是没有清理，这个时候，如果不清理是可以取到的。但是先清理就会导致，本次session的也会被清理掉了
            # 只要已经过期，即使数据还没来得及删除，也不能因为“还能取到”就继续使用。
            # 否则 TTL 就会失效：每次过期后都先读取并刷新 last_used，相当于旧 KV 永远可以续命。
            self._evict_expired_locked()
            entry = self.kv_cache_manager.get(session_id)

            if entry is not None:
                # 设置新的时间
                self._last_used[session_id] = self._clock()

            return entry

    # 删除对应session_id的kv cache
    def delete(self, session_id: str) -> int:
        with self._lock:
            return self._delete_locked(session_id)

    # 主动触发过期删除的动作
    # 返回已经过期 且删除掉的 session_id list
    def evict_expired(self) -> list[str]:
        with self._lock:
            return self._evict_expired_locked()
    # 这里为什么不加锁呢？这种内部方法 再上面的调用中，都已经获取了lock。但是如果外部直接调用会不会有问题
    # 名字以 _locked 结尾的内部方法，只允许在已经持有 _lock 的调用链中执行。
    # 会有风险。 Python 的单个下划线只是“内部使用”的命名约定，不是真正的访问权限限制
    def _evict_expired_locked(self) -> list[str]:
        now = self._clock()
        # 先找到所有已经满足 now - last_used >= ttl_seconds的session_id
        expired = [
            session_id
            for session_id, last_used in self._last_used.items()
            if now - last_used >= self.ttl_seconds
        ]
        """
        expired = [...]
        for session_id in expired:
            self._delete_locked(session_id)
        这样删除 _last_used 中的元素时，不会直接修改正在遍历的原字典，避免“迭代过程中字典大小改变”的问题。
        """
        for session_id in expired:
            self._delete_locked(session_id)

        return expired
    # 内部方法 删除过期的kv_cached
    # 所以这里的含义是 lifecycle 同时需要处理 kv_cache_manger的实际的kv_cache 和 内存预算管理器中关于session_id 的信息
    def _delete_locked(self, session_id: str) -> int:
        # 先从内部的last_used 弹出对应的session_id 为了方式key error 所以有个None
        self._last_used.pop(session_id, None)
        # 在释放对应的kv_cache
        self.kv_cache_manager.delete(session_id)
        # 释放session 的实际使用空间
        # return 也就是本次释放了多少字节的 Session 预算
        return self.memory_budget.release_session(session_id)

    # 查询session_id的最近一次使用时间
    def last_used(self, session_id: str) -> float | None:
        with self._lock:
            return self._last_used.get(session_id)
