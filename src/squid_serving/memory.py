from dataclasses import dataclass
from threading import Lock
from uuid import uuid4


class MemoryBudgetExceeded(MemoryError):
    pass


# memory 预算数据结构
# reservation_id 预算申请ID
# nbytes 申请多大空间
# 一次预算预留的凭证
@dataclass(frozen=True)
class MemoryReservation:
    reservation_id: str
    nbytes: int

# 内存预算管理器
# 所有 Session 共享同一个 MemoryBudgetManager
# 在 serve.py 中只创建了一次：memory_budget = MemoryBudgetManager(...)
# 随后同时注入 HTTP Server 和 TTLCacheLifecycle，所以所有请求、Session 的 KV 预算都在同一本账里。
class MemoryBudgetManager:
    def __init__(self, total_bytes: int):
        if type(total_bytes) is not int or total_bytes <= 0:
            raise ValueError("total_bytes 必须是正整数")
        # 整个服务允许使用的 KV 总预算
        self._total_bytes = total_bytes
        # 当前所有“活动预留”的总和，尚未正式计入 Session
        self._reserved_bytes = 0
        # 只保存当前仍活跃的预留，不是分配历史
        self._reservations = {}
        # 难道是一个session一个内存预算管理器吗？应该是所有session一个
        # 所有 Session 共享同一个 MemoryBudgetManager
        # session_id → 该 Session 已提交的真实 KV 字节数
        self._session_bytes = {}
        # 预算管理器的自身锁
        # 保护上述账本数据
        self._lock = Lock()

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return self._reserved_bytes

    """
        请求开始生成
        → reserve()，占用一笔活动预留
        → 此时还没有真实最终 KV，不计入 _session_bytes
        
        生成成功
        → commit_session()
        → 移除活动预留
        → 按真实 KV 更新 _session_bytes
        
        生成失败或取消
        → release_if_active()
        → 只移除活动预留，不修改 _session_bytes
    """
    @property
    def available_bytes(self) -> int:
        with self._lock:
            # 所有session已经提交的真实的kv 字节数
            session_bytes = sum(self._session_bytes.values())
            # 可用字节数 = 整个服务允许使用的 KV 总预算 - 当前所有“活动预留”的总和，尚未正式计入 Session - 所有session已经提交的真实的kv 字节数
            # 有些预算已经预留给某个请求，但还没有完成生成并提交到 Session 账本。
            return (
                self._total_bytes
                - self._reserved_bytes
                - session_bytes
            )

    # 获取session_id已经提交的真实kv 字节数
    def session_bytes(self, session_id: str) -> int:
        with self._lock:
            return self._session_bytes.get(session_id, 0)

    # 申请预留 返回 memory 预算数据结构
    def reserve(self, nbytes: int) -> MemoryReservation:
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("预留字节数不能为负数")

        with self._lock:
            # 计算可分配空间
            available = (
                self._total_bytes
                - self._reserved_bytes
                - sum(self._session_bytes.values())
            )
            # 申请空间超出当前可分配空间
            if nbytes > available:
                raise MemoryBudgetExceeded(
                    f"请求预留 {nbytes} 字节，"
                    f"当前仅剩 {available} 字节"
                )
            # 生成预算账单
            reservation = MemoryReservation(
                reservation_id=uuid4().hex,
                nbytes=nbytes,
            )
            # 记录当前预算id对应的数据结构
            self._reservations[reservation.reservation_id] = reservation
            # 更新 当前所有“活动预留”的总和，尚未正式计入 Session
            self._reserved_bytes += nbytes
            # 返回本次预算申请账单
            return reservation

    # 释放预算账单
    # release()：严格释放
    # 它要求这笔预留必须仍然活跃，否则说明可能发生了：
    # 重复释放；
    # 使用错误凭证；
    # 预算生命周期有 bug。
    # 这种异常能帮助开发者尽早发现问题。
    def release(self, reservation: MemoryReservation):
        with self._lock:
            # pop 并防止keyError
            existing = self._reservations.pop(
                reservation.reservation_id,
                None,
            )

            if existing is None:
                raise RuntimeError("预留不存在或已经释放")

            # 相当于空间释放，因为available是每次使用的时候实时计算，所以只记录已分配区域即可
            self._reserved_bytes -= existing.nbytes

    # release_if_active()：宽容清理
    # 预留存在就释放，不存在就不做任何事，也不报错。
    def release_if_active(self, reservation: MemoryReservation):
        with self._lock:
            existing = self._reservations.pop(
                reservation.reservation_id,
                None,
            )

            if existing is not None:
                self._reserved_bytes -= existing.nbytes

    # 提交session账单
    # actual_bytes 是整个 Session 最终的真实 KV 总量，不是本轮新增量。
    # reservation 当前session使用的哪一个已经生成的预算账单
    def commit_session(
        self,
        session_id: str,
        actual_bytes: int,
        reservation: MemoryReservation,
    ):
        if type(actual_bytes) is not int or actual_bytes < 0:
            raise ValueError("actual_bytes 不能为负数")

        with self._lock:
            # 传入的 reservation 用来证明“我要结算哪笔预留”；账本里的 existing 用来确认“它是否仍有效，以及最初到底预留了多少”。
            existing = self._reservations.get(
                reservation.reservation_id
            )
            if existing is None:
                raise RuntimeError("预留不存在或已经释放")
            # 获取当前session已经获取过的所有空间
            previous_bytes = self._session_bytes.get(
                session_id,
                0,
            )
            # 表示这个 Session 当前最多允许拥有多少 KV
            # previous_bytes：生成前已经入账的旧 KV 总量, existing.nbytes：本轮预留的增量预算
            allowed_bytes = previous_bytes + existing.nbytes
            # actual_bytes 是实际使用了多少空间，如果实际使用的空间超过了 历史 + 本次申请账单的空间 就拒绝
            # actual_bytes 不是本轮增量，而是整个 Session 的总 KV
            # 这里是不是在generate之前比较好？不行，生成之前无法知道本轮对话会生成多少个新的token 所以也就无法提前预留。
            # 所以一个session的可用空间是要有上限的。
            # 生成前不知道真实值，但可以预留最大估计值 因为有 max_new_tokens的限制。因此，生成前可以按最多生成这么多 Token做保守预留
            # 生成前：预留估计上限 生成后：得到真实 actual_bytes，再核对
            # 所以 allowed_bytes 是本轮提交时允许达到的总 KV 上限
            if actual_bytes > allowed_bytes:
                raise MemoryBudgetExceeded(
                    f"Session 实际 KV 为 {actual_bytes} 字节，"
                    f"本次允许上限为 {allowed_bytes} 字节"
                )
            # 已经分配成功了，这次的申请预算账单就可以出_reservations
            # pop() 这里没有提供默认值，是因为前面已经在同一把锁内确认过 existing 存在，所以这里正常情况下不会不存在。
            self._reservations.pop(
                reservation.reservation_id
            )
            # 当前所有“活动预留”的总和 就需要减去已经分配给session的
            # 减去的是 existing.nbytes 的全部预留额，不是实际使用差额。因为这笔预留已经结算完成，无论估计额度是否全部用上，都不再是活动预留。
            self._reserved_bytes -= existing.nbytes
            # 整体替换 Session 的真实总 KV 入账
            self._session_bytes[session_id] = actual_bytes

    # 用类实现的上下文管理器
    """
    它的使用方式大致是：
    with memory_budget.reservation(100) as reservation:
        # 使用这笔预算
        ...
    memory_budget.reservation(100) 此时只是创建并返回一个 ReservationScope 对象，还没有真正预留。
    进入with的时候 Python调用 scope.__enter__() 于是执行 self.value = manager.reserve(nbytes); return self.value
    离开 with 时，无论正常结束还是发生异常，Python 都会调用：scope.__exit__(...) 于是执行：manager.release_if_active(self.value) 自动清理这笔预留。

    所以 with 后面的表达式必须返回一个实现“上下文管理器协议”的对象，核心就是这两个方法：
        __enter__()
        __exit__(exc_type, exc_value, traceback)
            
    """
    def reservation(self, nbytes: int):
        # 区分self具体的指代，这里是指 MemoryBudgetManager
        manager = self

        class ReservationScope:
            def __enter__(self):
                # 这里的self指 ReservationScope
                # manager.reserve 等价于 memoryBudgetManager.reserve
                self.value = manager.reserve(nbytes)
                return self.value

            def __exit__(self, exc_type, exc_value, traceback):
                # manager.release_if_active 等价于 memoryBudgetManager.release_if_active
                manager.release_if_active(self.value)

        return ReservationScope()

    # 释放session 的实际使用空间
    # 这里为什么不需要进行相应的减去操作 因为我们的session已使用空间是保存在_session_bytes中
    # 前文计算可分配空间的公式是
    # available = (self._total_bytes - self._reserved_bytes - sum(self._session_bytes.values()))
    def release_session(self, session_id: str) -> int:
        with self._lock:
            released_bytes = self._session_bytes.pop(
                session_id,
                0,
            )
            return released_bytes

