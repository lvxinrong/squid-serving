import pytest

from squid_serving.memory import (
    MemoryBudgetExceeded,
    MemoryBudgetManager,
)


def test_reserve_and_release_restores_capacity():
    budget = MemoryBudgetManager(100)

    with budget.reservation(60) as reservation:
        assert reservation.nbytes == 60
        assert budget.reserved_bytes == 60
        assert budget.available_bytes == 40

    assert budget.reserved_bytes == 0
    assert budget.available_bytes == 100


def test_over_budget_is_rejected_without_changing_ledger():
    budget = MemoryBudgetManager(100)
    reservation = budget.reserve(70)

    with pytest.raises(MemoryBudgetExceeded):
        budget.reserve(40)

    assert budget.reserved_bytes == 70
    assert budget.available_bytes == 30

    budget.release(reservation)
    assert budget.available_bytes == 100


def test_double_release_is_rejected():
    budget = MemoryBudgetManager(100)
    reservation = budget.reserve(30)
    budget.release(reservation)

    with pytest.raises(RuntimeError):
        budget.release(reservation)

    assert budget.reserved_bytes == 0
    assert budget.available_bytes == 100


def test_exception_inside_reservation_releases_capacity():
    budget = MemoryBudgetManager(100)

    with pytest.raises(RuntimeError, match="boom"):
        with budget.reservation(40):
            raise RuntimeError("boom")

    assert budget.reserved_bytes == 0
    assert budget.available_bytes == 100


def test_commit_session_moves_reservation_into_session_bytes():
    budget = MemoryBudgetManager(100)

    with budget.reservation(60) as reservation:
        budget.commit_session(
            "session-a",
            50,
            reservation,
        )

    assert budget.reserved_bytes == 0
    assert budget.session_bytes("session-a") == 50
    assert budget.available_bytes == 50


def test_session_can_grow_within_additional_reservation():
    budget = MemoryBudgetManager(100)

    with budget.reservation(50) as reservation:
        budget.commit_session(
            "session-a",
            50,
            reservation,
        )

    with budget.reservation(20) as reservation:
        budget.commit_session(
            "session-a",
            65,
            reservation,
        )

    assert budget.session_bytes("session-a") == 65
    assert budget.available_bytes == 35


def test_full_recompute_can_shrink_session_bytes():
    budget = MemoryBudgetManager(100)

    with budget.reservation(50) as reservation:
        budget.commit_session(
            "session-a",
            50,
            reservation,
        )

    with budget.reservation(0) as reservation:
        budget.commit_session(
            "session-a",
            40,
            reservation,
        )

    assert budget.session_bytes("session-a") == 40
    assert budget.available_bytes == 60


def test_actual_bytes_above_reservation_is_rejected():
    budget = MemoryBudgetManager(100)

    with budget.reservation(50) as reservation:
        budget.commit_session(
            "session-a",
            50,
            reservation,
        )

        with pytest.raises(MemoryBudgetExceeded):
            with budget.reservation(10) as next_reservation:
                budget.commit_session(
                    "session-a",
                    70,
                    next_reservation,
                )

        assert budget.session_bytes("session-a") == 50
        assert budget.available_bytes == 50

def test_release_session_restores_capacity():
    budget = MemoryBudgetManager(100)

    with budget.reservation(50) as reservation:
        budget.commit_session(
            "session-a",
            50,
            reservation,
        )

    assert budget.available_bytes == 50

    assert budget.release_session("session-a") == 50
    assert budget.session_bytes("session-a") == 0
    assert budget.available_bytes == 100

    assert budget.release_session("session-a") == 0
