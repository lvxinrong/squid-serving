from threading import Event, Thread
import pytest
from squid_serving.scheduler import (
    FIFOScheduler,
    ScheduleRequest,
)
from squid_serving.scheduler import RequestState



def make_request(name: str) -> ScheduleRequest:
    return ScheduleRequest(
        request_id=name,
        session_id="test-session",
    )


def test_acquire_follows_fifo_order():
    scheduler = FIFOScheduler()

    first = scheduler.submit(make_request("first"))
    second = scheduler.submit(make_request("second"))
    third = scheduler.submit(make_request("third"))

    scheduler.acquire(first)
    scheduler.release(first)

    scheduler.acquire(second)
    scheduler.release(second)

    scheduler.acquire(third)
    scheduler.release(third)


def test_second_request_waits_for_first_release():
    scheduler = FIFOScheduler()
    first_ticket = scheduler.submit(make_request("first"))
    second_ticket = scheduler.submit(make_request("second"))
    second_acquired = Event()

    scheduler.acquire(first_ticket)

    def run_second():
        scheduler.acquire(second_ticket)
        second_acquired.set()
        scheduler.release(second_ticket)

    thread = Thread(target=run_second)
    thread.start()

    assert not second_acquired.wait(0.1)

    scheduler.release(first_ticket)

    assert second_acquired.wait(1)
    thread.join(timeout=1)
    assert not thread.is_alive()


def test_slot_releases_execution_after_exception():
    scheduler = FIFOScheduler()

    with pytest.raises(RuntimeError, match="boom"):
        with scheduler.slot(make_request("boom")):
            raise RuntimeError("boom")

    ticket = scheduler.submit(make_request("next"))
    scheduler.acquire(ticket)
    scheduler.release(ticket)

def test_scheduler_tracks_successful_request():
    scheduler = FIFOScheduler()
    request = make_request("success")

    with scheduler.slot(request) as ticket:
        scheduler.finish(ticket)

    assert scheduler.tracker.current_state(
        request.request_id
    ) == RequestState.FINISHED

    history = scheduler.tracker.history(request.request_id)
    assert [
        event.to_state for event in history
    ] == [
        RequestState.WAITING,
        RequestState.RUNNING,
        RequestState.FINISHED,
    ]


def test_scheduler_tracks_failed_request():
    scheduler = FIFOScheduler()
    request = make_request("failure")

    with scheduler.slot(request) as ticket:
        scheduler.fail(ticket)

    assert scheduler.tracker.current_state(
        request.request_id
    ) == RequestState.FAILED

    history = scheduler.tracker.history(request.request_id)
    assert [
        event.to_state for event in history
    ] == [
        RequestState.WAITING,
        RequestState.RUNNING,
        RequestState.FAILED,
    ]

