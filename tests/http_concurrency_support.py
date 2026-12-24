import json
import threading
import urllib.request
from types import SimpleNamespace
import torch
from squid_serving.memory import MemoryBudgetManager
from squid_serving.http_api import ModelHTTPServer
from squid_serving.scheduler import FIFOScheduler
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)
from squid_serving.scheduler.continuous_dispatcher import (
    ContinuousOutputDispatcher,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
)
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)
from squid_serving.cache import InMemoryKVCacheManager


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


class BatchHttpFakeModel:
    def __call__(
        self,
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offset=0,
        position_offsets=None,
        history_mask=None,
    ):
        assert use_cache is True

        batch_size, input_length = input_ids.shape
        past_length = (
            past_kv[0][0].shape[2]
            if past_kv is not None
            else 0
        )
        computed = (
            past_length + input_length
            if past_kv is not None
            else position_offset + input_length
        )

        logits = torch.zeros(batch_size, 1, 16)
        logits[:, 0, 2] = 1.0

        key = torch.full(
            (batch_size, 1, computed, 1),
            float(computed),
        )
        value = torch.full(
            (batch_size, 1, computed, 1),
            float(computed + 1),
        )
        return logits, [(key, value)]


def start_batch_http_server():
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
    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    server_thread.start()

    return (
        server,
        server_thread,
        session_store,
        scheduler,
        kv_cache_manager,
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


def start_continuous_http_test_server(model=None):
    model = model or BatchHttpFakeModel()
    tokenizer = FakeTokenizer()
    session_store = InMemorySessionStore()
    kv_cache_manager = InMemoryKVCacheManager()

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

    return (
        server,
        server_thread,
        session_store,
        kv_cache_manager,
        worker,
    )
