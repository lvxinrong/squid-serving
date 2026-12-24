import json
import threading
import urllib.request
import torch
from squid_serving.memory import MemoryBudgetManager
from squid_serving.http_api import ModelHTTPServer
from squid_serving.scheduler import FIFOScheduler
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)
import pytest
from urllib.error import HTTPError
from squid_serving.scheduler.continuous_dispatcher import (
    ContinuousOutputDispatcher,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
)
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)
import http.client
import socket
import struct
from squid_serving.cache import InMemoryKVCacheManager
from http_concurrency_support import (
    FakeTokenizer,
    BatchHttpFakeModel,
    start_batch_http_server,
    done_event,
    start_continuous_http_test_server,
)


def test_continuous_generate_streams_and_commits_session():
    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()
    tokenizer = FakeTokenizer()
    model = BatchHttpFakeModel()

    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )
    worker = ContinuousBatchWorker(
        runner,
        eos_id=tokenizer.eos_token_id,
    )
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=16,
    )

    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
        scheduler=FIFOScheduler(),
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
        continuous_dispatcher=dispatcher,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    try:
        request = urllib.request.Request(
            "http://127.0.0.1:"
            f"{server.server_address[1]}"
            "/v1/continuous_generate",
            data=json.dumps({
                "prompt": "A",
                "max_new_tokens": 3,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.headers.get_content_type() == (
                "text/event-stream"
            )
            request_id = response.headers["X-Request-ID"]
            body = response.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    events = [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    token_events = [
        event for event in events
        if not event.get("done")
    ]
    done = done_event(events)

    assert [
        event["token_id"]
        for event in token_events
    ] == [2, 2, 2]
    assert [
        event["text"]
        for event in token_events
    ] == ["B", "B", "B"]

    assert done["request_id"] == request_id
    assert done["finish_reason"] == "length"
    assert done["num_computed_tokens"] == 6
    assert done["reused_token_count"] == 0

    session = session_store.get(done["session_id"])
    assert session.messages == [
        {
            "role": "user",
            "content": "A",
        },
        {
            "role": "assistant",
            "content": "BBB",
        },
    ]

    entry = kv_cache_manager.get(done["session_id"])
    assert entry.cached_token_count == 6
    assert len(entry.token_ids) == 7
    assert entry.past_kv[0][0].shape[0] == 1
    assert entry.past_kv[0][0].shape[2] == 6


def test_continuous_http_joins_batch_without_mixing_sse():
    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()
    tokenizer = FakeTokenizer()

    class GatedBatchHttpFakeModel(BatchHttpFakeModel):
        def __init__(self):
            self.calls = 0
            self.blocked = False
            self.decode_started = threading.Event()
            self.release_decode = threading.Event()

        def __call__(
            self,
            input_ids,
            past_kv=None,
            **kwargs,
        ):
            self.calls += 1

            if past_kv is not None and not self.blocked:
                self.blocked = True
                self.decode_started.set()
                if not self.release_decode.wait(timeout=5):
                    raise RuntimeError("等待 Decode 释放超时")

            return super().__call__(
                input_ids,
                past_kv=past_kv,
                **kwargs,
            )

    model = GatedBatchHttpFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )
    worker = ContinuousBatchWorker(
        runner,
        eos_id=tokenizer.eos_token_id,
    )
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=16,
    )

    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
        scheduler=FIFOScheduler(),
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
        continuous_dispatcher=dispatcher,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    responses = {}
    b_response_started = threading.Event()
    request_threads = []

    def send(name, prompt, max_new_tokens):
        request = urllib.request.Request(
            "http://127.0.0.1:"
            f"{server.server_address[1]}"
            "/v1/continuous_generate",
            data=json.dumps({
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(
            request,
            timeout=10,
        ) as response:
            request_id = response.headers["X-Request-ID"]
            if name == "B":
                # Handler 在发送响应头前已经注册 Channel 并提交请求。
                b_response_started.set()
            body = response.read().decode("utf-8")

        responses[name] = {
            "request_id": request_id,
            "events": [
                json.loads(line.removeprefix("data: "))
                for line in body.splitlines()
                if line.startswith("data: ")
            ],
        }

    try:
        thread_a = threading.Thread(
            target=send,
            args=("A", "A", 4),
        )
        request_threads.append(thread_a)
        thread_a.start()

        # A 已完成 Prefill，并阻塞在第一次真实 Decode 中。
        assert model.decode_started.wait(timeout=2)

        thread_b = threading.Thread(
            target=send,
            args=("B", "C", 2),
        )
        request_threads.append(thread_b)
        thread_b.start()

        # B 的 Handler 已提交请求并返回 SSE 响应头。
        assert b_response_started.wait(timeout=2)
        model.release_decode.set()
    finally:
        model.release_decode.set()

        for thread in request_threads:
            thread.join(timeout=5)

        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    assert all(
        not thread.is_alive()
        for thread in request_threads
    )

    events_a = responses["A"]["events"]
    events_b = responses["B"]["events"]
    done_a = done_event(events_a)
    done_b = done_event(events_b)

    assert done_a["request_id"] == responses["A"]["request_id"]
    assert done_b["request_id"] == responses["B"]["request_id"]
    assert done_a["session_id"] != done_b["session_id"]

    assert len([
        event for event in events_a
        if not event.get("done")
    ]) == 4
    assert len([
        event for event in events_b
        if not event.get("done")
    ]) == 2

    assert [
        event["text"] for event in events_a
        if not event.get("done")
    ] == ["B", "B", "B", "B"]
    assert [
        event["text"] for event in events_b
        if not event.get("done")
    ] == ["B", "B"]

    assert done_a["finish_reason"] == "length"
    assert done_b["finish_reason"] == "length"
    assert done_a["num_computed_tokens"] == 7
    assert done_b["num_computed_tokens"] == 5

    # A：Prefill + 3 次 Decode。
    # B：独立 Prefill + 与 A 共享一次 Decode。
    # 合计 5 次，而不是完全串行的 6 次。
    assert model.calls == 5

    schedule_events = worker.drain_schedule_events()
    assert any(
        event.step == 2
        and event.action == "prefill"
        and event.request_ids == (done_b["request_id"],)
        for event in schedule_events
    )
    assert any(
        event.step == 2
        and event.action == "decode"
        and set(event.request_ids) == {
            done_a["request_id"],
            done_b["request_id"],
        }
        for event in schedule_events
    )

    session_a = session_store.get(done_a["session_id"])
    session_b = session_store.get(done_b["session_id"])
    assert session_a.messages[-1]["content"] == "BBBB"
    assert session_b.messages[-1]["content"] == "BB"

    entry_a = kv_cache_manager.get(done_a["session_id"])
    entry_b = kv_cache_manager.get(done_b["session_id"])

    assert entry_a.cached_token_count == 7
    assert entry_b.cached_token_count == 5
    assert entry_a.past_kv[0][0].shape[2] == 7

    # B 加入 A 时历史较短，执行态曾有一个左 Padding。
    # 写回 Session 前必须被移除。
    assert entry_b.past_kv[0][0].shape[2] == 5


def test_continuous_http_rejects_invalid_payloads():
    (
        server,
        server_thread,
        session_store,
        kv_cache_manager,
        worker,
    ) = start_continuous_http_test_server()

    invalid_payloads = [
        {
            "prompt": "",
            "max_new_tokens": 3,
        },
        {
            "prompt": "A",
            "max_new_tokens": 0,
        },
        {
            "prompt": "A",
            "max_new_tokens": "3",
        },
    ]

    try:
        for payload in invalid_payloads:
            request = urllib.request.Request(
                "http://127.0.0.1:"
                f"{server.server_address[1]}"
                "/v1/continuous_generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with pytest.raises(HTTPError) as exc_info:
                urllib.request.urlopen(request, timeout=5)

            assert exc_info.value.code == 400
            error = json.loads(
                exc_info.value.read().decode("utf-8")
            )
            assert "error" in error
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    assert worker.runner.requests == []
    assert worker.runner.waiting == []
    assert worker.runner.pending == []
    assert worker.runner.state is None


def test_continuous_http_returns_503_when_not_configured():
    (
        server,
        server_thread,
        session_store,
        scheduler,
        kv_cache_manager,
    ) = start_batch_http_server()

    try:
        request = urllib.request.Request(
            "http://127.0.0.1:"
            f"{server.server_address[1]}"
            "/v1/continuous_generate",
            data=json.dumps({
                "prompt": "A",
                "max_new_tokens": 3,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with pytest.raises(HTTPError) as exc_info:
            urllib.request.urlopen(request, timeout=5)

        assert exc_info.value.code == 503
        error = json.loads(
            exc_info.value.read().decode("utf-8")
        )
        assert error == {
            "error": "continuous_serving_unavailable",
        }
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_continuous_http_client_disconnect_cancels_generation():
    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()
    tokenizer = FakeTokenizer()

    class DisconnectFakeModel(BatchHttpFakeModel):
        def __init__(self):
            self.calls = 0
            self.decode_calls = 0
            self.decode_started = threading.Event()
            self.release_decode = threading.Event()
            self.release_second_decode = threading.Event()

        def __call__(
            self,
            input_ids,
            past_kv=None,
            **kwargs,
        ):
            self.calls += 1

            if past_kv is not None:
                self.decode_calls += 1

                if self.decode_calls == 1:
                    self.decode_started.set()
                    if not self.release_decode.wait(timeout=5):
                        raise RuntimeError("等待第一次 Decode 释放超时")

                elif self.decode_calls == 2:
                    if not self.release_second_decode.wait(
                        timeout=5
                    ):
                        raise RuntimeError("等待第二次 Decode 释放超时")


            return super().__call__(
                input_ids,
                past_kv=past_kv,
                **kwargs,
            )

    class ObservedContinuousBatchRunner(ContinuousBatchRunner):
        def __init__(self, *args, **kwargs):
            self.cancel_observed = threading.Event()
            self.cancelled_ids = []
            super().__init__(*args, **kwargs)

        def cancel(
            self,
            request_id,
            finish_reason="cancelled",
        ):
            cancelled = super().cancel(
                request_id,
                finish_reason=finish_reason,
            )
            if cancelled:
                self.cancelled_ids.append(request_id)
                self.cancel_observed.set()
            return cancelled


    class ObservedContinuousBatchWorker(ContinuousBatchWorker):
        def __init__(self, *args, **kwargs):
            self.cancel_requested = threading.Event()
            super().__init__(*args, **kwargs)

        def cancel(self, request_id):
            self.cancel_requested.set()
            return super().cancel(request_id)


    model = DisconnectFakeModel()
    runner = ObservedContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )
    worker = ObservedContinuousBatchWorker(
        runner,
        eos_id=tokenizer.eos_token_id,
    )
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=16,
    )

    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
        scheduler=FIFOScheduler(),
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
        continuous_dispatcher=dispatcher,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    connection = None
    response = None
    client_socket = None

    try:
        connection = http.client.HTTPConnection(
            "127.0.0.1",
            server.server_address[1],
            timeout=5,
        )
        connection.connect()
        client_socket = connection.sock
        connection.request(
            "POST",
            "/v1/continuous_generate",
            body=json.dumps({
                "prompt": "A",
                "max_new_tokens": 4,
            }),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        request_id = response.getheader("X-Request-ID")


        # 先收到 Prefill Token，证明 SSE 已经建立。
        first_line = response.readline().decode("utf-8")
        assert first_line.startswith("data: ")
        first_event = json.loads(
            first_line.removeprefix("data: ")
        )
        assert first_event["token_id"] == 2

        assert model.decode_started.wait(timeout=2)

        # SO_LINGER=0：close 时发送 TCP RST，
        # 明确模拟客户端异常断开，而不是正常读完或优雅关闭。
        client_socket.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_LINGER,
            struct.pack("ii", 1, 0),
        )
        client_socket.close()

        connection.close()
        response.close()
        response = None

        model.release_decode.set()

        # Writer 一旦发现网络错误，应立即请求 Worker 取消。
        assert worker.cancel_requested.wait(timeout=5)

        # 若 Worker 正阻塞在第二次 Decode，此时允许它返回；
        # 它应在最后一个 Forward 前处理取消。
        model.release_second_decode.set()
        assert runner.cancel_observed.wait(timeout=5)

    finally:
        model.release_decode.set()
        model.release_second_decode.set()

        if response is not None:
            response.close()
        if connection is not None:
            connection.close()

        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    assert runner.cancelled_ids == [request_id]
    assert 2 <= model.calls < 4
    assert session_store._sessions == {}
    assert runner.state is None
    assert runner._has_work() is False


def test_continuous_http_timeout_cancels_without_commit():
    class TimeoutFakeModel(BatchHttpFakeModel):
        def __init__(self):
            self.calls = 0
            self.started = threading.Event()
            self.allow_forward = threading.Event()

        def __call__(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                self.started.set()
                assert self.allow_forward.wait(timeout=2)
            return super().__call__(*args, **kwargs)

    class TimeoutWorker(ContinuousBatchWorker):
        def __init__(self, *args, **kwargs):
            self.timeout_requested = threading.Event()
            super().__init__(*args, **kwargs)

        def cancel(
            self,
            request_id,
            finish_reason="cancelled",
        ):
            if finish_reason == "timeout":
                self.timeout_requested.set()
            return super().cancel(
                request_id,
                finish_reason=finish_reason,
            )

    tokenizer = FakeTokenizer()
    model = TimeoutFakeModel()
    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
    )
    worker = TimeoutWorker(
        runner,
        eos_id=tokenizer.eos_token_id,
    )
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=16,
    )

    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
        scheduler=FIFOScheduler(),
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
        request_timeout_seconds=0.05,
        continuous_dispatcher=dispatcher,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    responses = {}

    def generate():
        request = urllib.request.Request(
            "http://127.0.0.1:"
            f"{server.server_address[1]}"
            "/v1/continuous_generate",
            data=json.dumps({
                "prompt": "A",
                "max_new_tokens": 8,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read().decode("utf-8")

        responses["events"] = [
            json.loads(line.removeprefix("data: "))
            for line in body.splitlines()
            if line.startswith("data: ")
        ]

    request_thread = threading.Thread(
        target=generate,
        daemon=True,
    )

    try:
        request_thread.start()
        assert model.started.wait(timeout=1)

        # Forward 仍阻塞时，Timer 必须已经提交 timeout 取消。
        assert worker.timeout_requested.wait(timeout=2)
        model.allow_forward.set()
        request_thread.join(timeout=5)
    finally:
        model.allow_forward.set()
        request_thread.join(timeout=5)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    assert not request_thread.is_alive()
    done = done_event(responses["events"])

    assert done["finish_reason"] == "timeout"
    assert model.calls == 1
    assert session_store._sessions == {}
    assert kv_cache_manager.get(done["session_id"]) is None
    assert runner.state is None
    assert runner._has_work() is False
