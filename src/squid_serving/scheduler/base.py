from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass

@dataclass(frozen=True)
class ScheduleRequest:
    request_id: str
    session_id: str | None
    priority: int = 0


class Scheduler(ABC):
    @abstractmethod
    def submit(self, request: ScheduleRequest):
        pass

    @abstractmethod
    def acquire(self, ticket):
        pass

    @abstractmethod
    def release(self, ticket):
        pass

    @abstractmethod
    def finish(self, ticket):
        pass

    @abstractmethod
    def fail(self, ticket):
        pass

    @abstractmethod
    def cancel(self, ticket):
        pass

    @abstractmethod
    def cancel_request(self, request_id: str):
        pass

    @abstractmethod
    def begin_commit(self, ticket):
        pass

    @abstractmethod
    def is_cancelling(self, ticket) -> bool:
        pass

    @contextmanager
    def slot(self, request: ScheduleRequest):
        ticket = self.submit(request)
        self.acquire(ticket)

        try:
            yield ticket
        finally:
            self.release(ticket)
