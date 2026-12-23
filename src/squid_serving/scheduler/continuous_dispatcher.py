import queue
import threading

from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)

class ContinuousRequestChannel:
    def __init__(self, request_id: str, max_token_queue: int):
        self.request_id = request_id
        self.tokens = queue.Queue(maxsize=max_token_queue)
        self.completion = queue.Queue(maxsize=1)
        self.overflowed = threading.Event()

    def get_token(self, timeout: float | None = None):
        return self.tokens.get(timeout=timeout)

    def get_completion(self, timeout: float | None = None):
        return self.completion.get(timeout=timeout)

"""
请求 Token 队列满
→ overflowed 标记
→ worker.cancel(request_id)
→ 该请求后续 Token 被丢弃，因为 SSE 已无法可靠继续
→ 其他请求继续分发
→ 对应 cancelled completion 仍通过独立队列交付
"""
class ContinuousOutputDispatcher:
    def __init__(self, worker: ContinuousBatchWorker, max_token_queue: int = 32,):
        self.worker = worker
        self.max_token_queue = max_token_queue
        self.error = None

        self._channels = {}
        self._channels_lock = threading.Lock()
        self._stop = threading.Event()
        self._started = False
        self._thread = threading.Thread(
            target=self._run,
            name="continuous-output-dispatcher",
            daemon=True,
        )

    def submit(self, request_id: str, session_id: str, input_ids: list[int], num_tokens: int
               ) -> ContinuousRequestChannel:
        channel = ContinuousRequestChannel(
            request_id=request_id,
            max_token_queue=self.max_token_queue,
        )

        with self._channels_lock:
            if request_id in self._channels:
                raise ValueError("request_id 不能重复")
            self._channels[request_id] = channel

        try:
            self.worker.submit(
                request_id=request_id,
                session_id=session_id,
                input_ids=input_ids,
                num_tokens=num_tokens,
            )
        except Exception:
            with self._channels_lock:
                self._channels.pop(request_id, None)
            raise

        return channel

    def start(self):
        if self._started:
            raise RuntimeError("Dispatcher 只能启动一次")
        self._started = True
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._started:
            self._thread.join()
        if self.error is not None:
            raise RuntimeError("输出分发失败") from self.error

    def _route_token(self, event):
        with self._channels_lock:
            channel = self._channels.get(event.request_id)

        if channel is None or channel.overflowed.is_set():
            return

        try:
            channel.tokens.put_nowait(event)
        except queue.Full:
            channel.overflowed.set()
            self.worker.cancel(event.request_id)

    def _drain_tokens(self, wait: bool):
        timeout = 0.05 if wait else 0

        try:
            event = self.worker.get_token_event(timeout=timeout)
        except queue.Empty:
            return

        while True:
            self._route_token(event)
            try:
                event = self.worker.get_token_event(timeout=0)
            except queue.Empty:
                return

    def _take_completions(self):
        completions = []
        while True:
            try:
                completions.append(
                    self.worker.get_completion(timeout=0)
                )
            except queue.Empty:
                return completions

    def _run(self):
        try:
            self._loop()
        except Exception as exc:
            self.error = exc

    def _loop(self):
        while not self._stop.is_set():
            self._drain_tokens(wait=True)
            completions = self._take_completions()

            if not completions:
                continue

            # Worker 先发布 Token，再发布完成结果。
            # 路由完成结果前再取一次 Token，保证最后 Token 先进入请求队列。
            self._drain_tokens(wait=False)

            for context, result in completions:
                with self._channels_lock:
                    channel = self._channels.pop(
                        context.request_id,
                        None,
                    )

                if channel is not None:
                    channel.completion.put((context, result))
