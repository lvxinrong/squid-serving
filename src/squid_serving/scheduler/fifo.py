from collections import deque
from threading import Condition

from squid_serving.scheduler.base import (
    ScheduleRequest,
    Scheduler,
)
from squid_serving.scheduler.state import (
    RequestCancelledError,
    RequestState,
    RequestStateTracker,
)


class FIFOScheduler(Scheduler):
    def __init__(self, tracker: RequestStateTracker | None = None):
        self._condition = Condition()
        self._waiting = deque()
        self._running = None
        self._tickets = {}
        self._cancelled = {}
        self._tracker = tracker or RequestStateTracker()

    def submit(self, request: ScheduleRequest):
        ticket = object()

        with self._condition:
            self._tracker.register(request.request_id)
            self._tickets[ticket] = request.request_id
            self._waiting.append(ticket)

        return ticket

    def acquire(self, ticket):
        with self._condition:
            self._raise_if_cancelled(ticket)

            while (
                self._running is not None
                or self._waiting[0] is not ticket
            ):
                self._condition.wait()
                self._raise_if_cancelled(ticket)

            request_id = self._tickets[ticket]
            self._tracker.transition(
                request_id,
                RequestState.RUNNING,
            )
            self._waiting.popleft()
            self._running = ticket

    def release(self, ticket):
        with self._condition:
            if self._running is not ticket:
                raise RuntimeError("只能释放当前正在执行的 ticket")

            request_id = self._tickets.get(ticket)

            if request_id is not None:
                current = self._tracker.current_state(request_id)
                if current == RequestState.CANCELLING:
                    self._tracker.transition(
                        request_id,
                        RequestState.CANCELLED,
                    )

            self._running = None
            self._tickets.pop(ticket, None)
            self._condition.notify_all()

    def cancel(self, ticket):
        with self._condition:
            request_id = self._tickets.get(ticket)
            if request_id is None:
                raise KeyError("未知或已结束的 ticket")

            current = self._tracker.current_state(request_id)

            if current == RequestState.CANCELLING:
                raise RuntimeError("请求已在取消中")

            if current == RequestState.WAITING:
                self._tracker.transition(
                    request_id,
                    RequestState.CANCELLED,
                )
                self._waiting.remove(ticket)
                self._cancelled[ticket] = request_id
                self._tickets.pop(ticket)

            elif current == RequestState.RUNNING:
                self._tracker.transition(
                    request_id,
                    RequestState.CANCELLING,
                )
            else:
                raise RuntimeError(
                    f"当前状态不能取消: {current.value}"
                )

            self._condition.notify_all()

    def cancel_request(self, request_id: str):
        with self._condition:
            ticket = next(
                (
                    ticket
                    for ticket, current_id in self._tickets.items()
                    if current_id == request_id
                ),
                None,
            )

        if ticket is None:
            raise KeyError(f"未知或已结束的 request_id: {request_id}")

        self.cancel(ticket)

    def begin_commit(self, ticket):
        with self._condition:
            if self._running is not ticket:
                raise RuntimeError("只能提交当前正在执行的 ticket")

            request_id = self._tickets[ticket]
            self._tracker.transition(
                request_id,
                RequestState.COMMITTING,
            )

    def is_cancelling(self, ticket) -> bool:
        with self._condition:
            request_id = self._tickets.get(ticket)
            if request_id is None:
                return False

            return (
                self._tracker.current_state(request_id)
                == RequestState.CANCELLING
            )

    def finish(self, ticket):
        self._complete(ticket, RequestState.FINISHED)

    def fail(self, ticket):
        self._complete(ticket, RequestState.FAILED)

    def _complete(self, ticket, outcome: RequestState):
        with self._condition:
            if self._running is not ticket:
                raise RuntimeError("只能结束当前正在执行的 ticket")

            request_id = self._tickets[ticket]
            self._tracker.transition(request_id, outcome)
            self._tickets.pop(ticket, None)

    def _raise_if_cancelled(self, ticket):
        if ticket in self._cancelled:
            request_id = self._cancelled.pop(ticket)
            raise RequestCancelledError(request_id)

    @property
    def tracker(self) -> RequestStateTracker:
        return self._tracker
