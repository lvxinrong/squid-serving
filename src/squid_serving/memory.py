from dataclasses import dataclass
from threading import Lock
from uuid import uuid4


class MemoryBudgetExceeded(MemoryError):
    pass


@dataclass(frozen=True)
class MemoryReservation:
    reservation_id: str
    nbytes: int


class MemoryBudgetManager:
    def __init__(self, total_bytes: int):
        if type(total_bytes) is not int or total_bytes <= 0:
            raise ValueError("total_bytes 必须是正整数")

        self._total_bytes = total_bytes
        self._reserved_bytes = 0
        self._reservations = {}
        self._session_bytes = {}
        self._lock = Lock()

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return self._reserved_bytes

    @property
    def available_bytes(self) -> int:
        with self._lock:
            session_bytes = sum(self._session_bytes.values())
            return (
                self._total_bytes
                - self._reserved_bytes
                - session_bytes
            )

    def session_bytes(self, session_id: str) -> int:
        with self._lock:
            return self._session_bytes.get(session_id, 0)

    def reserve(self, nbytes: int) -> MemoryReservation:
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("预留字节数不能为负数")

        with self._lock:
            available = (
                self._total_bytes
                - self._reserved_bytes
                - sum(self._session_bytes.values())
            )

            if nbytes > available:
                raise MemoryBudgetExceeded(
                    f"请求预留 {nbytes} 字节，"
                    f"当前仅剩 {available} 字节"
                )

            reservation = MemoryReservation(
                reservation_id=uuid4().hex,
                nbytes=nbytes,
            )
            self._reservations[
                reservation.reservation_id
            ] = reservation
            self._reserved_bytes += nbytes

            return reservation

    def release(self, reservation: MemoryReservation):
        with self._lock:
            existing = self._reservations.pop(
                reservation.reservation_id,
                None,
            )

            if existing is None:
                raise RuntimeError("预留不存在或已经释放")

            self._reserved_bytes -= existing.nbytes

    def release_if_active(self, reservation: MemoryReservation):
        with self._lock:
            existing = self._reservations.pop(
                reservation.reservation_id,
                None,
            )

            if existing is not None:
                self._reserved_bytes -= existing.nbytes

    def commit_session(
        self,
        session_id: str,
        actual_bytes: int,
        reservation: MemoryReservation,
    ):
        if type(actual_bytes) is not int or actual_bytes < 0:
            raise ValueError("actual_bytes 不能为负数")

        with self._lock:
            existing = self._reservations.get(
                reservation.reservation_id
            )
            if existing is None:
                raise RuntimeError("预留不存在或已经释放")

            previous_bytes = self._session_bytes.get(
                session_id,
                0,
            )
            allowed_bytes = previous_bytes + existing.nbytes

            if actual_bytes > allowed_bytes:
                raise MemoryBudgetExceeded(
                    f"Session 实际 KV 为 {actual_bytes} 字节，"
                    f"本次允许上限为 {allowed_bytes} 字节"
                )

            self._reservations.pop(
                reservation.reservation_id
            )
            self._reserved_bytes -= existing.nbytes
            self._session_bytes[session_id] = actual_bytes

    def reservation(self, nbytes: int):
        manager = self

        class ReservationScope:
            def __enter__(self):
                self.value = manager.reserve(nbytes)
                return self.value

            def __exit__(self, exc_type, exc_value, traceback):
                manager.release_if_active(self.value)

        return ReservationScope()

    def release_session(self, session_id: str) -> int:
        with self._lock:
            released_bytes = self._session_bytes.pop(
                session_id,
                0,
            )
            return released_bytes

