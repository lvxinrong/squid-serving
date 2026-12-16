import time

import pytest

from squid_serving.scheduler import (
    FIFOScheduler,
    RequestCancelledError,
    RequestState,
    ScheduleRequest,
)
from squid_serving.scheduler.timeout import RequestTimeoutMonitor
import threading


def make_request(request_id: str):
    return ScheduleRequest(
        request_id=request_id,
        session_id="test-session",
    )


def wait_for_expiration(monitor: RequestTimeoutMonitor):
    deadline = time.monotonic() + 1

    while time.monotonic() < deadline:
        if monitor.expired:
            return

        time.sleep(0.005)

    pytest.fail("请求未在预期时间内超时")

class ObservedFIFOScheduler(FIFOScheduler):
    def __init__(self):
        super().__init__()
        self.cancel_attempted = threading.Event()

    def cancel_request(self, request_id: str):
        try:
            return super().cancel_request(request_id)
        finally:
            self.cancel_attempted.set()



def test_timeout_cancels_running_request():
    scheduler = FIFOScheduler()
    ticket = scheduler.submit(make_request("running"))
    scheduler.acquire(ticket)

    monitor = RequestTimeoutMonitor(
        scheduler,
        request_id="running",
        timeout_seconds=0.02,
    )
    monitor.start()

    try:
        wait_for_expiration(monitor)

        assert scheduler.tracker.current_state(
            "running"
        ) == RequestState.CANCELLING
    finally:
        monitor.close()
        scheduler.release(ticket)

    assert scheduler.tracker.current_state(
        "running"
    ) == RequestState.CANCELLED


def test_timeout_wakes_waiting_acquire():
    scheduler = FIFOScheduler()
    first = scheduler.submit(make_request("first"))
    second = scheduler.submit(make_request("second"))
    scheduler.acquire(first)

    monitor = RequestTimeoutMonitor(
        scheduler,
        request_id="second",
        timeout_seconds=0.02,
    )
    monitor.start()

    try:
        with pytest.raises(RequestCancelledError):
            scheduler.acquire(second)

        assert monitor.expired
        assert scheduler.tracker.current_state(
            "second"
        ) == RequestState.CANCELLED
    finally:
        monitor.close()
        scheduler.release(first)

def test_timeout_after_commit_started_does_not_cancel():
    scheduler = ObservedFIFOScheduler()
    ticket = scheduler.submit(make_request("commit-first"))
    scheduler.acquire(ticket)
    scheduler.begin_commit(ticket)

    monitor = RequestTimeoutMonitor(
        scheduler,
        request_id="commit-first",
        timeout_seconds=0.02,
    )
    monitor.start()

    try:
        assert scheduler.cancel_attempted.wait(1)
        assert not monitor.expired
        assert scheduler.tracker.current_state(
            "commit-first"
        ) == RequestState.COMMITTING
    finally:
        monitor.close()

        if scheduler.tracker.current_state(
            "commit-first"
        ) == RequestState.COMMITTING:
            scheduler.finish(ticket)

        scheduler.release(ticket)

    assert scheduler.tracker.current_state(
        "commit-first"
    ) == RequestState.FINISHED

