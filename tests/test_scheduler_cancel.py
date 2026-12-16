import pytest

from squid_serving.scheduler import (
    FIFOScheduler,
    RequestCancelledError,
    RequestState,
)


def make_request(name: str):
    from squid_serving.scheduler import ScheduleRequest

    return ScheduleRequest(
        request_id=name,
        session_id="test-session",
    )


def test_cancel_waiting_request_prevents_acquire():
    scheduler = FIFOScheduler()
    first = scheduler.submit(make_request("first"))
    second = scheduler.submit(make_request("second"))

    scheduler.acquire(first)
    scheduler.cancel(second)

    with pytest.raises(RequestCancelledError):
        scheduler.acquire(second)

    assert scheduler.tracker.current_state(
        "second"
    ) == RequestState.CANCELLED

    scheduler.release(first)


def test_cancel_running_request_completes_on_release():
    scheduler = FIFOScheduler()
    ticket = scheduler.submit(make_request("running"))

    scheduler.acquire(ticket)
    scheduler.cancel(ticket)

    assert scheduler.tracker.current_state(
        "running"
    ) == RequestState.CANCELLING

    scheduler.release(ticket)

    assert scheduler.tracker.current_state(
        "running"
    ) == RequestState.CANCELLED


def test_duplicate_cancel_is_rejected():
    scheduler = FIFOScheduler()
    ticket = scheduler.submit(make_request("duplicate"))

    scheduler.acquire(ticket)
    scheduler.cancel(ticket)

    with pytest.raises(RuntimeError, match="取消中"):
        scheduler.cancel(ticket)

    scheduler.release(ticket)


def test_finished_request_cannot_be_cancelled():
    scheduler = FIFOScheduler()
    request = make_request("finished")

    with scheduler.slot(request) as ticket:
        scheduler.finish(ticket)

    with pytest.raises(KeyError):
        scheduler.cancel(ticket)


def test_cancel_by_request_id_works():
    scheduler = FIFOScheduler()
    ticket = scheduler.submit(make_request("by-id"))

    scheduler.acquire(ticket)
    scheduler.cancel_request("by-id")

    assert scheduler.tracker.current_state(
        "by-id"
    ) == RequestState.CANCELLING

    scheduler.release(ticket)

    assert scheduler.tracker.current_state(
        "by-id"
    ) == RequestState.CANCELLED


def test_cancel_unknown_request_id_is_rejected():
    scheduler = FIFOScheduler()

    with pytest.raises(KeyError):
        scheduler.cancel_request("missing")


def test_cancel_after_commit_started_is_rejected():
    scheduler = FIFOScheduler()
    ticket = scheduler.submit(make_request("commit-first"))

    scheduler.acquire(ticket)
    scheduler.begin_commit(ticket)

    with pytest.raises(RuntimeError, match="不能取消"):
        scheduler.cancel(ticket)

    scheduler.finish(ticket)

    assert scheduler.tracker.current_state(
        "commit-first"
    ) == RequestState.FINISHED


def test_commit_after_cancel_is_rejected():
    scheduler = FIFOScheduler()
    ticket = scheduler.submit(make_request("cancel-first"))

    scheduler.acquire(ticket)
    scheduler.cancel(ticket)

    with pytest.raises(ValueError, match="非法状态迁移"):
        scheduler.begin_commit(ticket)

    scheduler.release(ticket)

    assert scheduler.tracker.current_state(
        "cancel-first"
    ) == RequestState.CANCELLED

