import queue
import threading
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
)

"""
一个单线程 Executor + 一个 BlockingQueue + 后台事件循环。
完整职责是：
1. 接收外部线程提交的请求
2. 将请求交给 ContinuousBatchRunner
3. 持续调用 run_step()，驱动 Prefill / Decode
4. 将 Token 事件、完成结果和调度事件搬到输出队列
5. 空闲时等待，关闭时处理完已有工作
"""
class ContinuousBatchWorker:
    _STOP = object()

    def __init__(self, runner: ContinuousBatchRunner, eos_id: int | None = None):
        self.runner = runner
        self.eos_id = eos_id

        self._incoming = queue.Queue()
        self._token_events = queue.Queue()
        self._completions = queue.Queue()
        self._schedule_events = queue.Queue()

        self._submit_lock = threading.Lock()
        self._accepting = True
        self._started = False
        self.error = None

        self._thread = threading.Thread(
            target = self._run,
            name="continuous-batch-worker",
            daemon=True,
        )

    def start(self):
        if self._started:
            raise RuntimeError("Worker 只能启动一次")

        self._started = True
        self._thread.start()

    def submit(self, request_id: str, session_id: str, input_ids: list[int], num_tokens: int):
        submission = {
            "request_id": request_id,
            "session_id": session_id,
            "input_ids": input_ids,
            "num_tokens": num_tokens,
        }

        with self._submit_lock:
            if not self._accepting:
                raise RuntimeError("Worker 已停止接收请求")

            self._incoming.put(("submit", submission))

    def cancel(
        self,
        request_id: str,
        finish_reason: str = "cancelled",
    ):
        with self._submit_lock:
            if not self._accepting:
                raise RuntimeError("Worker 已停止接收请求")
            self._incoming.put((
                "cancel",
                {
                    "request_id": request_id,
                    "finish_reason": finish_reason,
                },
            ))


    def get_token_event(self, timeout: float | None = None):
        return self._token_events.get(timeout=timeout)

    def get_completion(self, timeout: float | None = None):
        return self._completions.get(timeout=timeout)


    def drain_schedule_events(self):
        events = []
        while True:
            try:
                events.append(self._schedule_events.get_nowait())
            except queue.Empty:
                return events

    def close(self):
        with self._submit_lock:
            if self._accepting:
                self._accepting = False
                self._incoming.put(self._STOP)

        if self._started:
            self._thread.join()

        if self.error is not None:
            raise RuntimeError("Continuous Worker 执行失败") from self.error

    def _publish(self):
        for event in self.runner.drain_events():
            self._schedule_events.put(event)

        for event in self.runner.drain_token_events():
            self._token_events.put(event)

        for completion in self.runner.drain_finished():
            self._completions.put(completion)

    def _run(self):
        try:
            self._loop()
        except Exception as exc:
            self.error = exc
            with self._submit_lock:
                self._accepting = False

    def _loop(self):
        stopping = False

        while True:
            has_work = self.runner._has_work()
            block = not stopping and not has_work

            try:
                item = self._incoming.get(block=block)
            except queue.Empty:
                item = None

            while item is not None:
                if item is self._STOP:
                    stopping = True
                    break

                operation, payload = item
                if operation == "submit":
                    self.runner.submit(**payload)
                elif operation == "cancel":
                    self.runner.cancel(**payload)
                else:
                    raise ValueError("未知 Worker 命令")

                try:
                    item = self._incoming.get_nowait()
                except queue.Empty:
                    item = None

            self._publish()

            if self.runner._has_work():
                self.runner.run_step(eos_id=self.eos_id)
                self._publish()
                continue

            if stopping:
                break