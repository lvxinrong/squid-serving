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
from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from http_concurrency_support import (
    FakeTokenizer,
    FakeModel,
    post,
    done_event,
    BlockingModel,
)


def test_first_token_eos_http_commits_session_with_single_done():
    class FirstTokenEosModel(FakeModel):
        def __init__(self):
            self.calls = 0

        def __call__(
            self,
            input_ids,
            position_offset=0,
            **kwargs,
        ):
            self.calls += 1
            computed = position_offset + input_ids.shape[1]

            logits = torch.zeros(1, 1, 16)
            logits[0, 0, 15] = 1.0
            return logits, computed

    model = FirstTokenEosModel()
    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()
    scheduler = FIFOScheduler()

    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        session_manager=SessionManager(session_store),
        kv_cache_manager=kv_cache_manager,
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    try:
        events = post(server.server_address[1], {
            "prompt": "A",
            "max_new_tokens": 8,
        })
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    # 首 Token 即 EOS：只执行一次 Prefill，没有 Decode。
    assert model.calls == 1

    # EOS 不产生可见 Token SSE，只产生一个 done。
    assert [
        event for event in events
        if not event.get("done")
    ] == []
    done_events = [
        event for event in events
        if event.get("done")
    ]
    assert len(done_events) == 1

    done = done_events[0]
    assert done["finish_reason"] == "eos"
    assert done["num_computed_tokens"] == 4
    assert scheduler.tracker.current_state(
        done["request_id"]
    ) == RequestState.FINISHED

    # EOS 已生成但不进入 KV；逻辑 Token 序列仍包含 EOS。
    entry = kv_cache_manager.get(done["session_id"])
    assert entry.cached_token_count == 4
    assert len(entry.token_ids) == 5
    assert entry.past_kv == 4

    # 请求成功提交，历史只追加一次，EOS 文本为空。
    session = session_store.get(done["session_id"])
    assert session.messages == [
        {
            "role": "user",
            "content": "A",
        },
        {
            "role": "assistant",
            "content": "",
        },
    ]


def test_cache_invalidated_while_waiting_recomputes_full_input():
    class RecordingBlockingModel(BlockingModel):
        def __init__(self):
            super().__init__()
            self.forward_inputs = []
            self.forward_offsets = []

        def __call__(
            self,
            input_ids,
            past_kv=None,
            use_cache=False,
            position_offset=0,
        ):
            self.forward_inputs.append(input_ids[0].tolist())
            self.forward_offsets.append(position_offset)

            return super().__call__(
                input_ids,
                past_kv=past_kv,
                use_cache=use_cache,
                position_offset=position_offset,
            )

    class ObservedScheduler(FIFOScheduler):
        def __init__(self):
            super().__init__()
            self.submit_count = 0
            self.second_submitted = threading.Event()

        def submit(self, request):
            ticket = super().submit(request)
            self.submit_count += 1
            if self.submit_count == 2:
                self.second_submitted.set()
            return ticket

    tokenizer = FakeTokenizer()
    session_store = InMemorySessionStore()
    session_manager = SessionManager(session_store)
    kv_cache_manager = InMemoryKVCacheManager()
    scheduler = ObservedScheduler()
    model = RecordingBlockingModel()

    # 先准备一条已有完整问答的 Session。
    first_turn = session_manager.prepare_turn(None, "A")
    session_manager.commit_turn(first_turn, "B")
    session_id = first_turn.session.session_id

    next_turn = session_manager.prepare_turn(session_id, "C")
    encoded = tokenizer.apply_chat_template(
        next_turn.messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    full_input_ids = encoded.input_ids[0].tolist()

    # 模拟上一轮：Prompt 为 [5,1,6,7]，随后采样普通 Token 2。
    # 只有前 4 个 Token 已进入 KV。
    kv_cache_manager.save(
        session_id,
        SessionCacheEntry(
            token_ids=(5, 1, 6, 7, 2),
            past_kv=4,
            cached_token_count=4,
        ),
    )

    reuse_before_invalidation = resolve_cache_reuse(
        kv_cache_manager.get(session_id),
        full_input_ids,
    )
    assert reuse_before_invalidation.reused_token_count == 4
    assert reuse_before_invalidation.position_offset == 4
    assert reuse_before_invalidation.input_ids == (
        full_input_ids[4:]
    )

    server = ModelHTTPServer(
        ("127.0.0.1", 0),
        model=model,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        session_manager=session_manager,
        kv_cache_manager=kv_cache_manager,
        scheduler=scheduler,
        memory_budget=MemoryBudgetManager(1_000_000),
        kv_bytes_per_token=1,
    )
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    responses = {}
    request_threads = []

    def send(name, payload):
        responses[name] = post(
            server.server_address[1],
            payload,
        )

    try:
        # 第一个请求占用 FIFO 执行槽，并阻塞在第一次 Forward。
        thread_1 = threading.Thread(
            target=send,
            args=("first", {
                "prompt": "D",
                "max_new_tokens": 1,
            }),
        )
        request_threads.append(thread_1)
        thread_1.start()
        assert model.started.wait(timeout=1)

        # 第二个请求进入等待队列，尚未获得执行槽。
        thread_2 = threading.Thread(
            target=send,
            args=("second", {
                "session_id": session_id,
                "prompt": "C",
                "max_new_tokens": 1,
            }),
        )
        request_threads.append(thread_2)
        thread_2.start()
        assert scheduler.second_submitted.wait(timeout=1)

        # 在等待期间使旧 KV 失效。
        assert kv_cache_manager.delete(session_id) is not None
        assert kv_cache_manager.get(session_id) is None

        model.allow_forward.set()
    finally:
        model.allow_forward.set()

        for thread in request_threads:
            thread.join(timeout=5)

        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    assert all(
        not thread.is_alive()
        for thread in request_threads
    )

    second_done = done_event(responses["second"])
    assert second_done["finish_reason"] == "length"
    assert second_done["reused_token_count"] == 0
    assert second_done["num_computed_tokens"] == (
        len(full_input_ids)
    )

    # 第二个请求获得执行槽后重新读取缓存，发现已失效，
    # 因此必须提交完整输入，从位置 0 开始。
    assert model.calls == 2
    assert model.forward_inputs[-1] == full_input_ids
    assert model.forward_offsets[-1] == 0

    entry = kv_cache_manager.get(session_id)
    assert entry.cached_token_count == len(full_input_ids)
    assert entry.token_ids == tuple(
        full_input_ids + [2]
    )
    assert entry.past_kv == len(full_input_ids)

    # 文本历史保留，本轮只追加一次。
    session = session_store.get(session_id)
    assert session.messages == [
        {
            "role": "user",
            "content": "A",
        },
        {
            "role": "assistant",
            "content": "B",
        },
        {
            "role": "user",
            "content": "C",
        },
        {
            "role": "assistant",
            "content": "B",
        },
    ]
