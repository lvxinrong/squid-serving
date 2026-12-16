import pytest

from squid_serving.session import InMemorySessionStore, SessionManager


def make_manager():
    return SessionManager(InMemorySessionStore())


def test_new_session_does_not_commit_before_generation():
    manager = make_manager()

    turn = manager.prepare_turn(None, "你好")

    assert len(turn.session.session_id) == 32
    assert turn.session.messages == []
    assert turn.messages == [
        {
            "role": "user",
            "content": "你好",
        }
    ]
    assert turn.committed is False

    with pytest.raises(KeyError):
        manager.store.get(turn.session.session_id)


def test_committed_history_is_used_in_next_turn():
    manager = make_manager()
    first_turn = manager.prepare_turn(None, "第一句")

    manager.commit_turn(first_turn, "第一个回答")

    second_turn = manager.prepare_turn(
        first_turn.session.session_id,
        "第二句",
    )

    assert second_turn.messages == [
        {
            "role": "user",
            "content": "第一句",
        },
        {
            "role": "assistant",
            "content": "第一个回答",
        },
        {
            "role": "user",
            "content": "第二句",
        },
    ]


def test_turn_cannot_commit_twice():
    manager = make_manager()
    turn = manager.prepare_turn(None, "你好")
    manager.commit_turn(turn, "回答")

    with pytest.raises(RuntimeError):
        manager.commit_turn(turn, "重复回答")


def test_unknown_session_is_rejected():
    manager = make_manager()

    with pytest.raises(KeyError):
        manager.prepare_turn("not-exists", "你好")
