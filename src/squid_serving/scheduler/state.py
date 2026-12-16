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
class StateTransition:
    request_id: str
    from_state: RequestState
    to_state: RequestState
    at: float

class RequestCancelledError(Exception):
    def __init__(self, request_id: str):
        self.request_id = request_id
        super().__init__(f"请求已取消: {request_id}")

class RequestStateTracker:
    def __init__(self, clock = time.monotonic):
        self._clock = clock
        self._states = {}
        self._history = {}
        self._lock = Lock()

    def register(self, request_id: str):
        with self._lock:
            if request_id in self._states:
                raise KeyError(f"request_id 已存在: {request_id}")

            self._states[request_id] = RequestState.WAITING
            self._history[request_id] = [
                StateTransition(
                    request_id=request_id,
                    from_state=RequestState.WAITING,
                    to_state=RequestState.WAITING,
                    at=self._clock(),
                )
            ]

    def transition(self, request_id: str, to_state: RequestState):
        with self._lock:
            current = self._states.get(request_id)
            if current is None:
                raise KeyError(f"未知 request_id: {request_id}")

            if to_state not in ALLOWED_TRANSITIONS[current]:
                raise ValueError(f"非法状态迁移: {current.value} → {to_state.value}")

            event = StateTransition(
                request_id=request_id,
                from_state=current,
                to_state=to_state,
                at=self._clock(),
            )
            self._states[request_id] = to_state
            self._history[request_id].append(event)

    def current_state(self, request_id: str) -> RequestState:
        with self._lock:
            try:
                return self._states[request_id]
            except KeyError as error:
                raise KeyError(f"未知 request_id: {request_id}") from error

    def history(self, request_id: str) -> tuple[StateTransition, ...]:
        with self._lock:
            try:
                return tuple(self._history[request_id])
            except KeyError as error:
                raise KeyError(f"未知 request_id: {request_id}") from error