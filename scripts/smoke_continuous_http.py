import json
import threading
import urllib.request

import torch
from transformers import AutoTokenizer

from smoke_continuous_worker import (
    MODEL_DIR,
    CountingModel,
    GatedWorkerModel,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.cache import InMemoryKVCacheManager
from squid_serving.http_api import ModelHTTPServer
from squid_serving.memory import MemoryBudgetManager
from squid_serving.scheduler import FIFOScheduler
from squid_serving.scheduler.continuous_dispatcher import (
    ContinuousOutputDispatcher,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
)
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)


def main():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = CountingModel(
        load_qwen3_dir(
            MODEL_DIR,
            context_size=256,
            device=device,
        ).eval()
    )
    worker_model = GatedWorkerModel(model)

    runner = ContinuousBatchRunner(
        model=worker_model,
        requests=[],
        device=device,
        max_batch_size=3,
    )
    worker = ContinuousBatchWorker(
        runner,
        eos_id=tokenizer.eos_token_id,
    )
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=32,
    )

    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()
    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=tokenizer,
        device=device,
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
        scheduler=FIFOScheduler(),
        memory_budget=MemoryBudgetManager(64 * 1024 * 1024),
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
            timeout=60,
        ) as response:
            request_id = response.headers["X-Request-ID"]
            if name == "B":
                # 响应头发送前，B 已注册 Channel 并进入 Worker 队列。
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
            args=(
                "A",
                "My favorite number is 42.",
                4,
            ),
        )
        request_threads.append(thread_a)
        thread_a.start()

        # A 已完成 Prefill，并阻塞在第一次 Decode。
        assert worker_model.decode_started.wait(timeout=10)

        thread_b = threading.Thread(
            target=send,
            args=(
                "B",
                "Please explain in detail why the sky is blue.",
                2,
            ),
        )
        request_threads.append(thread_b)
        thread_b.start()

        # B 已提交，但 Worker 仍阻塞在 A 的 Decode 中。
        assert b_response_started.wait(timeout=10)
        worker_model.release_decode.set()
    finally:
        worker_model.release_decode.set()

        for thread in request_threads:
            thread.join(timeout=30)

        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

    assert all(
        not thread.is_alive()
        for thread in request_threads
    )

    events_a = responses["A"]["events"]
    events_b = responses["B"]["events"]
    tokens_a = [
        event for event in events_a
        if not event.get("done")
    ]
    tokens_b = [
        event for event in events_b
        if not event.get("done")
    ]
    done_a = next(
        event for event in events_a
        if event.get("done")
    )
    done_b = next(
        event for event in events_b
        if event.get("done")
    )

    assert done_a["request_id"] == responses["A"]["request_id"]
    assert done_b["request_id"] == responses["B"]["request_id"]
    assert done_a["session_id"] != done_b["session_id"]

    assert [
        event["token_id"]
        for event in tokens_a
    ] == [151667, 198, 32313, 11]
    assert [
        event["token_id"]
        for event in tokens_b
    ] == [151667, 198]

    assert done_a["finish_reason"] == "length"
    assert done_b["finish_reason"] == "length"
    assert done_a["num_computed_tokens"] == 19
    assert done_b["num_computed_tokens"] == 19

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

    for done, token_events in (
        (done_a, tokens_a),
        (done_b, tokens_b),
    ):
        session = session_store.get(done["session_id"])
        expected_text = "".join(
            event["text"]
            for event in token_events
        )
        assert session.messages[-1]["content"] == expected_text

        entry = kv_cache_manager.get(done["session_id"])
        assert entry.cached_token_count == (
            done["num_computed_tokens"]
        )
        assert len(entry.token_ids) == (
            done["num_computed_tokens"] + 1
        )
        assert entry.past_kv[0][0].shape[0] == 1
        assert entry.past_kv[0][0].shape[2] == (
            done["num_computed_tokens"]
        )

    assert runner.pending == []
    assert runner.waiting == []
    assert runner.requests == []
    assert runner.all_results == {}
    assert runner.state is None

    print(f"real_http_a_tokens={tokens_a}")
    print(f"real_http_b_tokens={tokens_b}")
    print(f"real_http_model_calls={model.calls}")
    print("Real Qwen HTTP clients share batch without mixing SSE")


if __name__ == "__main__":
    main()
