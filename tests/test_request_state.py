import pytest

from squid_serving.scheduler import (
    RequestState,
    RequestStateTracker,
)


def test_request_lifecycle_records_ordered_transitions():
    times = iter([0.0, 1.5, 3.0])
    tracker = RequestStateTracker(clock=lambda: next(times))

    tracker.register("request-a")
    tracker.transition("request-a", RequestState.RUNNING)
    tracker.transition("request-a", RequestState.FINISHED)

    assert tracker.current_state("request-a") == RequestState.FINISHED

    history = tracker.history("request-a")

    assert len(history) == 3
    assert history[0].to_state == RequestState.WAITING
    assert history[0].at == 0.0
    assert history[1].from_state == RequestState.WAITING
    assert history[1].to_state == RequestState.RUNNING
    assert history[1].at == 1.5
    assert history[2].from_state == RequestState.RUNNING
    assert history[2].to_state == RequestState.FINISHED
    assert history[2].at == 3.0


def test_invalid_transition_does_not_mutate_state():
    tracker = RequestStateTracker(clock=lambda: 1.0)
    tracker.register("request-a")

    with pytest.raises(ValueError, match="非法状态迁移"):
        tracker.transition("request-a", RequestState.FINISHED)

    assert tracker.current_state("request-a") == RequestState.WAITING
    assert len(tracker.history("request-a")) == 1


def test_cancel_flow_uses_cancelling_before_terminal():
    times = iter([0.0, 1.0, 2.0, 3.0])
    tracker = RequestStateTracker(clock=lambda: next(times))
    tracker.register("request-a")
    tracker.transition("request-a", RequestState.RUNNING)

    with pytest.raises(ValueError, match="非法状态迁移"):
        tracker.transition("request-a", RequestState.CANCELLED)

    assert tracker.current_state("request-a") == RequestState.RUNNING

    tracker.transition("request-a", RequestState.CANCELLING)
    tracker.transition("request-a", RequestState.CANCELLED)

    assert tracker.current_state("request-a") == RequestState.CANCELLED

    with pytest.raises(ValueError, match="非法状态迁移"):
        tracker.transition("request-a", RequestState.RUNNING)


def test_duplicate_request_id_is_rejected():
    tracker = RequestStateTracker(clock=lambda: 0.0)

    tracker.register("request-a")

    with pytest.raises(KeyError, match="已存在"):
        tracker.register("request-a")

    assert tracker.current_state("request-a") == RequestState.WAITING
    assert len(tracker.history("request-a")) == 1
