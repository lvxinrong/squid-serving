import time
from dataclasses import dataclass
from enum import Enum
from threading import Lock

class RequestState(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    CANCELLING = "cancelling"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    FAILED = "failed"
    COMMITTING = "committing"

"""
关键规则:
WAITING → RUNNING → FINISHED
WAITING → CANCELLED
RUNNING → CANCELLING → CANCELLED
RUNNING → COMMITTING → FINISHED / FAILED
CANCELLING → FAILED
"""
ALLOWED_TRANSITIONS = {
    RequestState.WAITING: {
        RequestState.RUNNING,
        RequestState.CANCELLED,
    },
    RequestState.RUNNING: {
        RequestState.CANCELLING,
        RequestState.COMMITTING,
        RequestState.FINISHED,
        RequestState.FAILED,
    },
    RequestState.CANCELLING: {
        RequestState.CANCELLED,
        RequestState.FAILED,
    },
    RequestState.COMMITTING: {
        RequestState.FINISHED,
        RequestState.FAILED,
    },
    RequestState.FINISHED: set(),
    RequestState.CANCELLED: set(),
    RequestState.FAILED: set(),
}

@dataclass(frozen=True)
# 状态机的底层封装数据对象 包含 当前请求id
# from_state 原本的状态
# to_state 下一个状态
# at 表示：这次状态迁移发生的时间
class StateTransition:
    request_id: str
    from_state: RequestState
    to_state: RequestState
    at: float

# 封装的请求取消异常
class RequestCancelledError(Exception):
    def __init__(self, request_id: str):
        self.request_id = request_id
        super().__init__(f"请求已取消: {request_id}")

# RequestStateTracker 每个 Scheduler 实例内部共享的一份 Tracker。
# self._tracker = tracker or RequestStateTracker()
# 一个 FIFOScheduler
# → 一个共享 RequestStateTracker
# → 管理这个 Scheduler 下多个 request_id 的状态
class RequestStateTracker:
    # time.monotonic() 返回的是  float 类型的秒数，例如：182345.678
    def __init__(self, clock = time.monotonic):
        # 获取时间所用的时钟函数
        # self._clock：时钟函数引用
        # self._clock()：调用它，得到当前时间值
        self._clock = clock
        # request_id 和 request_id当前状态的映射关系
        self._states = {}
        # 所有request_id状态流转历史
        self._history = {}
        # RequestStateTracker 自己持有的锁
        self._lock = Lock()

    # 把一个 request_id 注册到 Tracker 中，初始化它的当前状态与历史记录。
    def register(self, request_id: str):
        # 获取锁成功后 执行后续动作，否则阻塞
        with self._lock:
            # 如果当前request_id已经注册过，_states中存在
            if request_id in self._states:
                raise KeyError(f"request_id 已存在: {request_id}")
            # states中初始化当前请求的状态
            self._states[request_id] = RequestState.WAITING
            # 历史记录中也保留本次创建的记录
            # 所以 from和to都是 WAITING
            # 请求以 WAITING 作为初始状态进入 Tracker，并记录注册时间。
            self._history[request_id] = [
                StateTransition(
                    request_id=request_id,
                    from_state=RequestState.WAITING,
                    to_state=RequestState.WAITING,
                    at=self._clock(),
                )
            ]

    # 状态流转函数
    def transition(self, request_id: str, to_state: RequestState):
        with self._lock:
            current = self._states.get(request_id)
            if current is None:
                raise KeyError(f"未知 request_id: {request_id}")
            # 状态流转校验，判断 current 是否可以流转到 to_state
            if to_state not in ALLOWED_TRANSITIONS[current]:
                raise ValueError(f"非法状态迁移: {current.value} → {to_state.value}")
            # 创建流转事件
            event = StateTransition(
                request_id=request_id,
                from_state=current,
                to_state=to_state,
                at=self._clock(),
            )
            # 更新当前请求的状态
            self._states[request_id] = to_state
            # 保留流转历史 这里可以看到_history的结构是 <String, List<StateTransition>>
            self._history[request_id].append(event)

    # 获取请求request_id的当前状态
    def current_state(self, request_id: str) -> RequestState:
        with self._lock:
            try:
                return self._states[request_id]
            except KeyError as error:
                raise KeyError(f"未知 request_id: {request_id}") from error
    # 获取request_id的历史 这里返回的 tuple[StateTransition, ...]
    # 应该当前的history 是包含所有状态，所以需要返回对应request_id的
    # 不把内部可变列表的引用暴露给调用方，而是返回一个独立的、不可变的历史快照。
    # tuple[StateTransition, ...] 表示 一个长度不固定的元组，其中每个元素都是 StateTransition
    def history(self, request_id: str) -> tuple[StateTransition, ...]:
        with self._lock:
            try:
                # 创建了一个新的元组容器，属于浅拷贝。
                # 这样调用方就不能通过 append()、remove() 等操作修改 Tracker 内部的列表。
                # 又因为 StateTransition 是 @dataclass(frozen=True) 字段不允许重新赋值，所以这种浅拷贝已经能满足当前保护历史记录的需求。
                return tuple(self._history[request_id])
            except KeyError as error:
                raise KeyError(f"未知 request_id: {request_id}") from error