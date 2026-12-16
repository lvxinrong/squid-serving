from threading import Lock, Timer

from squid_serving.scheduler.base import Scheduler

class RequestTimeoutMonitor:
    def __init__(self, scheduler: Scheduler, request_id: str, timeout_seconds: float):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")

        self._scheduler = scheduler
        self._request_id = request_id
        self._lock = Lock()
        self._expired = False
        self._closed = False
        self._timer = Timer(timeout_seconds, self._on_timeout)
        self._timer.daemon = True

    def _on_timeout(self):
        with self._lock:
            if self._closed:
                return

            try:
                self._scheduler.cancel_request(self._request_id)
            except (KeyError, RuntimeError):
                return

            self._expired = True

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("已关闭的超时监控器不能启动")

            self._timer.start()

    @property
    def expired(self) -> bool:
        with self._lock:
            return self._expired

    def close(self):
        with self._lock:
            self._closed = True
            self._timer.cancel()
    