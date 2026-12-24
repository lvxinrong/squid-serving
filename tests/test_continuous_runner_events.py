import threading
import torch
from squid_serving.scheduler.continuous_runner import ContinuousBatchRunner
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)
from continuous_runner_support import ContinuousFakeModel


def test_token_events_cover_prefill_and_shared_decode():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    runner.submit("A", "session-A", [1], 3)
    runner.submit("B", "session-B", [5], 4)

    runner.run_step()
    runner.run_step()
    runner.submit("C", "session-C", [9, 10], 3)

    while runner._has_work():
        runner.run_step()

    token_events = runner.drain_token_events()

    assert [
        (
            event.step,
            event.request_id,
            event.token_id,
            event.phase,
        )
        for event in token_events
    ] == [
        (0, "A", 2, "prefill"),
        (0, "B", 6, "prefill"),
        (1, "A", 3, "decode"),
        (1, "B", 7, "decode"),
        (2, "C", 11, "prefill"),
        (2, "A", 4, "decode"),
        (2, "B", 8, "decode"),
        (2, "C", 12, "decode"),
        (3, "B", 9, "decode"),
        (3, "C", 13, "decode"),
    ]

    assert runner.drain_token_events() == ()


def test_token_events_include_final_eos_token():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
    )

    runner.submit(
        request_id="A",
        session_id="session-A",
        input_ids=[1],
        num_tokens=5,
    )
    run_result = runner.run(eos_id=3)

    assert model.calls == 2
    assert run_result.results[0].generated_token_ids == [2, 3]
    assert run_result.results[0].finish_reason == "eos"

    token_events = runner.drain_token_events()
    assert [
        (
            event.step,
            event.request_id,
            event.token_id,
            event.phase,
        )
        for event in token_events
    ] == [
        (0, "A", 2, "prefill"),
        (1, "A", 3, "decode"),
    ]

    assert runner.drain_token_events() == ()


def test_worker_accepts_submit_during_decode():
    decode_started = threading.Event()
    release_decode = threading.Event()

    class GatedModel(ContinuousFakeModel):
        def __call__(
            self,
            input_ids,
            past_kv=None,
            **kwargs,
        ):
            if (
                past_kv is not None
                and not release_decode.is_set()
            ):
                decode_started.set()
                if not release_decode.wait(timeout=5):
                    raise RuntimeError("等待 Decode 释放超时")

            return super().__call__(
                input_ids,
                past_kv=past_kv,
                **kwargs,
            )

    model = GatedModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )
    worker = ContinuousBatchWorker(runner)
    worker.start()

    try:
        worker.submit("A", "session-A", [1], 3)
        worker.submit("B", "session-B", [5], 4)

        assert decode_started.wait(timeout=2)

        # 此时 Worker 仍阻塞在 Decode Forward 中。
        # 当前线程只向 incoming Queue 写入 C，不直接触碰 Runner。
        worker.submit("C", "session-C", [9, 10], 3)
        release_decode.set()

        contexts = {}
        completions = {}
        for _ in range(3):
            context, result = worker.get_completion(timeout=5)
            contexts[context.request_id] = context
            completions[context.request_id] = result

        token_events = [
            worker.get_token_event(timeout=5)
            for _ in range(10)
        ]
    finally:
        release_decode.set()
        worker.close()

    assert model.calls == 5
    assert {
        request_id: context.original_index
        for request_id, context in contexts.items()
    } == {
        "A": 0,
        "B": 1,
        "C": 2,
    }

    assert {
        request_id: result.generated_token_ids
        for request_id, result in completions.items()
    } == {
        "A": [2, 3, 4],
        "B": [6, 7, 8, 9],
        "C": [11, 12, 13],
    }

    event_token_ids = {
        "A": [],
        "B": [],
        "C": [],
    }
    for event in token_events:
        event_token_ids[event.request_id].append(
            event.token_id
        )

    assert event_token_ids == {
        "A": [2, 3, 4],
        "B": [6, 7, 8, 9],
        "C": [11, 12, 13],
    }

    schedule_events = worker.drain_schedule_events()
    assert any(
        event.step == 2
        and event.action == "prefill"
        and event.request_ids == ("C",)
        for event in schedule_events
    )
