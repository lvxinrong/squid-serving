import threading
from squid_serving.scheduler import RequestState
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
import time
from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
)
from http_concurrency_support import (
    FakeTokenizer,
    BatchHttpFakeModel,
    start_batch_http_server,
    post_json,
)


def test_batch_generate_returns_json_and_commits_sessions():
    session_store = InMemorySessionStore()
    scheduler = FIFOScheduler()
    kv_cache_manager = InMemoryKVCacheManager()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=BatchHttpFakeModel(),
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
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
        response = post_json(port, {
            "max_new_tokens": 2,
            "requests": [
                {
                    "request_id": "request-a",
                    "prompt": "A",
                },
                {
                    "request_id": "request-b",
                    "prompt": "B",
                },
            ],
        }, "/v1/batch_generate")

        assert len(response["requests"]) == 2

        result_a, result_b = response["requests"]
        assert result_a["request_id"] == "request-a"
        assert result_b["request_id"] == "request-b"

        for result in (result_a, result_b):
            assert result["generated_token_ids"] == [2, 2]
            assert result["text"] == "BB"
            assert result["finish_reason"] == "length"
            assert result["num_computed_tokens"] == 5
            assert result["reused_token_count"] == 0

            session = session_store.get(result["session_id"])
            assert session.messages[-2:] == [
                {
                    "role": "user",
                    "content": (
                        "A"
                        if result["request_id"] == "request-a"
                        else "B"
                    ),
                },
                {
                    "role": "assistant",
                    "content": "BB",
                },
            ]

            entry = kv_cache_manager.get(result["session_id"])
            assert len(entry.token_ids) == 6
            assert entry.cached_token_count == 5
            assert entry.past_kv[0][0].shape[0] == 1

        assert scheduler.tracker.current_state(
            response["batch_id"]
        ) == RequestState.FINISHED
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_batch_generate_rejects_invalid_payload_before_scheduler():
    (
        server,
        server_thread,
        session_store,
        scheduler,
        kv_cache_manager,
    ) = start_batch_http_server()
    port = server.server_address[1]

    try:
        with pytest.raises(HTTPError) as caught:
            post_json(port, {
                "max_new_tokens": 2,
                "requests": [
                    {
                        "request_id": "request-a",
                        "prompt": "A",
                    },
                ],
            }, "/v1/batch_generate")

        assert caught.value.code == 400
        assert session_store._sessions == {}
        assert kv_cache_manager._entries == {}
        assert scheduler.tracker._states == {}
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_batch_generate_unknown_session_commits_nothing():
    (
        server,
        server_thread,
        session_store,
        scheduler,
        kv_cache_manager,
    ) = start_batch_http_server()
    port = server.server_address[1]

    try:
        with pytest.raises(HTTPError) as caught:
            post_json(port, {
                "max_new_tokens": 2,
                "requests": [
                    {
                        "request_id": "request-a",
                        "prompt": "A",
                    },
                    {
                        "request_id": "request-b",
                        "session_id": "missing-session",
                        "prompt": "B",
                    },
                ],
            }, "/v1/batch_generate")

        assert caught.value.code == 404
        assert session_store._sessions == {}
        assert kv_cache_manager._entries == {}
        assert scheduler._running is None
        assert list(
            scheduler.tracker._states.values()
        ) == [RequestState.FAILED]
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)


def test_batch_generate_rejects_mixed_cache_without_partial_commit():
    (
        server,
        server_thread,
        session_store,
        scheduler,
        kv_cache_manager,
    ) = start_batch_http_server()
    port = server.server_address[1]

    session_manager = SessionManager(session_store)
    turn = session_manager.prepare_turn(None, "A")
    session_manager.commit_turn(turn, "B")
    existing_session_id = turn.session.session_id
    messages_before = session_store.get(
        existing_session_id
    ).messages

    key = torch.zeros(1, 1, 1, 1)
    value = torch.zeros(1, 1, 1, 1)
    kv_cache_manager.save(
        existing_session_id,
        SessionCacheEntry(
            token_ids=(),
            past_kv=[(key, value)],
            cached_token_count=0,
        ),
    )
    entry_before = kv_cache_manager.get(existing_session_id)

    try:
        with pytest.raises(HTTPError) as caught:
            post_json(port, {
                "max_new_tokens": 2,
                "requests": [
                    {
                        "request_id": "request-a",
                        "session_id": existing_session_id,
                        "prompt": "C",
                    },
                    {
                        "request_id": "request-b",
                        "prompt": "B",
                    },
                ],
            }, "/v1/batch_generate")

        assert caught.value.code == 400
        assert session_store._sessions.keys() == {
            existing_session_id,
        }
        assert session_store.get(
            existing_session_id
        ).messages == messages_before
        assert kv_cache_manager.get(
            existing_session_id
        ) is entry_before
        release_deadline = time.monotonic() + 1
        with scheduler._condition:
            while scheduler._running is not None:
                remaining = release_deadline - time.monotonic()
                if remaining <= 0:
                    break
                scheduler._condition.wait(remaining)

        assert scheduler._running is None

        assert list(
            scheduler.tracker._states.values()
        ) == [RequestState.FAILED]
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
