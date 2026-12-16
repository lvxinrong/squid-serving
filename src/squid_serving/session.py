from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

@dataclass
class Session:
    session_id: str
    messages: list[dict[str, str]] = field(default_factory=list)


@dataclass
class SessionTurn:
    session: Session
    messages: list[dict[str, str]]
    user_input: str
    committed: bool = False

class InMemorySessionStore:
    def __init__(self):
        self._sessions = {}

    def create(self) -> Session:
        return Session(session_id=uuid4().hex)

    def get(self, session_id: str) -> Session:
        try:
            return deepcopy(self._sessions[session_id])
        except KeyError as error:
            raise KeyError(f"session 不存在: {session_id}") from error

    def save(self, session: Session):
        self._sessions[session.session_id] = deepcopy(session)


class SessionManager:
    def __init__(self, store: InMemorySessionStore):
        self.store = store

    def prepare_turn(self, session_id: str | None, user_input: str,) -> SessionTurn:
        session = self.store.create() if session_id is None else self.store.get(session_id)
        messages = [
            *session.messages,
            {
                "role": "user",
                "content": user_input,
            },
        ]

        return SessionTurn(
            session=session,
            messages=messages,
            user_input=user_input,
        )

    def commit_turn(self, turn: SessionTurn, assistant_output: str,):
        if turn.committed:
            raise RuntimeError("当前 SessionTurn 已提交，不能重复提交")

        turn.session.messages.extend([
            {
                "role": "user",
                "content": turn.user_input,
            },
            {
                "role": "assistant",
                "content": assistant_output,
            },
        ])

        self.store.save(turn.session)

        turn.committed = True
