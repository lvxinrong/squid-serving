import json
import threading
import urllib.request
from types import SimpleNamespace
from squid_serving.scheduler import RequestState
import torch
from squid_serving.memory import MemoryBudgetManager
from squid_serving.cache import InMemoryKVCacheManager
from squid_serving.http_api import ModelHTTPServer
from squid_serving.scheduler import FIFOScheduler, ScheduleRequest
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)
import pytest
from urllib.error import HTTPError
import time


class FakeTokenizer:
    eos_token_id = 15

    def __init__(self):
        self.vocab = {
            "A": 1,
            "B": 2,
            "C": 3,
            "D": 4,
            "<u>": 5,
            "</u>": 6,
            "<a>": 7,
            "</a>": 8,
        }
        self.reverse_vocab = {
            value: key
            for key, value in self.vocab.items()
        }

    def apply_chat_template(
        self,
        messages,
        tokenize,
        add_generation_prompt,
        return_tensors,
        return_dict,
    ):
        token_ids = []

        for message in messages:
            if message["role"] == "user":
                token_ids.append(self.vocab["<u>"])
                end_token = self.vocab["</u>"]
            else:
                token_ids.append(self.vocab["<a>"])
                end_token = self.vocab["</a>"]

            for char in message["content"]:
                token_ids.append(self.vocab[char])

            token_ids.append(end_token)

        if add_generation_prompt:
            token_ids.append(self.vocab["<a>"])

        return SimpleNamespace(
            input_ids=torch.tensor([token_ids])
        )

    def decode(self, token_ids, **kwargs):
        return "".join(
            self.reverse_vocab[token_id]
            for token_id in token_ids
            if token_id != self.eos_token_id
        )


class FakeModel:
    def __call__(
        self,
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offset=0,
    ):
        assert use_cache is True

        computed = position_offset + input_ids.shape[1]
        logits = torch.zeros(1, 1, 16)
        logits[0, 0, 2] = 1.0

        return logits, computed


def post(port, payload):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=5) as response:
        body = response.read().decode("utf-8")

    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def done_event(events):
    return next(event for event in events if event.get("done"))


def test_same_session_concurrent_requests_commit_both_turns():
    session_store = InMemorySessionStore()
    scheduler = FIFOScheduler()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=InMemoryKVCacheManager(),
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
    )
    port = server.server_address[1]
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    try:
        first_events = post(port, {
            "prompt": "A",
            "max_new_tokens": 1,
        })
        first_done = done_event(first_events)
        session_id = first_done["session_id"]

        assert scheduler.tracker.current_state(
            first_done["request_id"]
        ) == RequestState.FINISHED

        barrier = threading.Barrier(3)
        responses = {}

        def send(prompt):
            barrier.wait()
            responses[prompt] = post(port, {
                "session_id": session_id,
                "prompt": prompt,
                "max_new_tokens": 1,
            })

        threads = [
            threading.Thread(target=send, args=("C",)),
            threading.Thread(target=send, args=("D",)),
        ]

        for thread in threads:
            thread.start()

        barrier.wait()

        for thread in threads:
            thread.join(timeout=5)

        assert all(not thread.is_alive() for thread in threads)
        assert set(responses) == {"C", "D"}

        session = session_store.get(session_id)
        messages = session.messages

        assert messages[:2] == [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
        ]
        assert len(messages) == 6

        later_users = {
            message["content"]
            for message in messages[2:]
            if message["role"] == "user"
        }
        later_assistants = [
            message["content"]
            for message in messages[2:]
            if message["role"] == "assistant"
        ]

        assert later_users == {"C", "D"}
        assert later_assistants == ["B", "B"]

        for prompt in ("C", "D"):
            done = done_event(responses[prompt])

            assert done["session_id"] == session_id
            assert scheduler.tracker.current_state(
                done["request_id"]
            ) == RequestState.FINISHED

    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_over_budget_request_is_failed_and_not_committed():
    session_store = InMemorySessionStore()
    scheduler = FIFOScheduler()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=InMemoryKVCacheManager(),
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1),
        kv_bytes_per_token=1,
    )
    port = server.server_address[1]
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    try:
        with pytest.raises(HTTPError) as caught:
            post(port, {
                "prompt": "A",
                "max_new_tokens": 1,
            })

        assert caught.value.code == 503

        body = json.loads(caught.value.read())
        assert body["error"] == "insufficient_memory"

        assert scheduler.tracker.current_state(
            body["request_id"]
        ) == RequestState.FAILED
        assert session_store._sessions == {}

    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


class BlockingModel(FakeModel):
    def __init__(self):
        self.started = threading.Event()
        self.allow_forward = threading.Event()
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1

        if self.calls == 1:
            self.started.set()
            assert self.allow_forward.wait(2)

        return super().__call__(*args, **kwargs)

def post_json(port, payload, path):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def test_cancel_during_prefill_does_not_commit_session():
    session_store = InMemorySessionStore()
    scheduler = FIFOScheduler()
    model = BlockingModel()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=InMemoryKVCacheManager(),
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
    )
    port = server.server_address[1]
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    model.allow_forward.clear()
    responses = {}
    responses["headers_ready"] = threading.Event()

    def generate():
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/generate",
            data=json.dumps({
                "prompt": "A",
                "max_new_tokens": 8,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=5) as response:
            responses["request_id"] = response.headers["X-Request-ID"]
            responses["headers_ready"].set()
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
        assert model.started.wait(1)

        assert responses["headers_ready"].wait(1)
        request_id = responses["request_id"]

        cancel_result = post_json(
            port,
            {"request_id": request_id},
            "/v1/cancel",
        )
        assert cancel_result["status"] == "cancelling"

        model.allow_forward.set()
        request_thread.join(timeout=5)
        assert not request_thread.is_alive()

        final_done = done_event(responses["events"])
        assert final_done["finish_reason"] == "cancelled"
        assert session_store._sessions == {}

    finally:
        model.allow_forward.set()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_timeout_during_prefill_does_not_commit_session():
    session_store = InMemorySessionStore()
    scheduler = FIFOScheduler()
    model = BlockingModel()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=InMemoryKVCacheManager(),
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
        request_timeout_seconds=0.05,
    )
    port = server.server_address[1]
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    responses = {}
    responses["headers_ready"] = threading.Event()

    def generate():
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/generate",
            data=json.dumps({
                "prompt": "A",
                "max_new_tokens": 8,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=5) as response:
            responses["request_id"] = response.headers["X-Request-ID"]
            responses["headers_ready"].set()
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
        assert model.started.wait(1)
        assert responses["headers_ready"].wait(1)

        request_id = responses["request_id"]
        deadline = time.monotonic() + 1

        while time.monotonic() < deadline:
            state = scheduler.tracker.current_state(request_id)

            if state == RequestState.CANCELLING:
                break

            time.sleep(0.005)
        else:
            pytest.fail("请求没有进入超时取消状态")

        model.allow_forward.set()
        request_thread.join(timeout=5)
        assert not request_thread.is_alive()

        final_done = done_event(responses["events"])
        assert final_done["finish_reason"] == "timeout"
        assert session_store._sessions == {}
        assert scheduler.tracker.current_state(
            request_id
        ) == RequestState.CANCELLED
    finally:
        model.allow_forward.set()
        request_thread.join(timeout=2)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_timeout_while_waiting_returns_504():
    session_store = InMemorySessionStore()
    scheduler = FIFOScheduler()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=InMemoryKVCacheManager(),
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
        request_timeout_seconds=0.05,
    )

    blocker = scheduler.submit(ScheduleRequest(
        request_id="blocker",
        session_id=None,
    ))
    scheduler.acquire(blocker)

    port = server.server_address[1]
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    try:
        with pytest.raises(HTTPError) as caught:
            post(port, {
                "prompt": "A",
                "max_new_tokens": 1,
            })

        assert caught.value.code == 504

        body = json.loads(caught.value.read())
        assert body["error"] == "request_timeout"
        assert scheduler.tracker.current_state(
            body["request_id"]
        ) == RequestState.CANCELLED
        assert session_store._sessions == {}
    finally:
        scheduler.finish(blocker)
        scheduler.release(blocker)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
