import threading
import torch
from squid_serving.batch_types import BatchRequestContext
from squid_serving.scheduler.continuous import ContinuousRequestSpec
from squid_serving.batch_step import (
    decode_one_step,
    finalize_batch_step,
    merge_batch_step_states,
    start_batch_step,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
    ContinuousExecutionRequest,
    _remove_finished,
)
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)

class ContinuousFakeModel:
    def __init__(self):
        self.calls = 0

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

        self.calls += 1
        batch_size, input_length = input_ids.shape
        past_length = (
            past_kv[0][0].shape[2]
            if past_kv is not None
            else 0
        )

        if history_mask is not None:
            assert history_mask.shape == (
                batch_size,
                past_length,
            )

        computed = (
            past_length + input_length
            if past_kv is not None
            else input_length
        )

        logits = torch.zeros(batch_size, 1, 16)
        for row in range(batch_size):
            next_id = (input_ids[row, -1].item() + 1) % 16
            logits[row, 0, next_id] = 1.0

        key = torch.full(
            (batch_size, 1, computed, 1),
            float(computed),
        )
        value = torch.full(
            (batch_size, 1, computed, 1),
            float(computed + 1),
        )
        return logits, [(key, value)]


def make_request(request_id, original_index, arrival, tokens, input_ids):
    return ContinuousExecutionRequest(
        spec=ContinuousRequestSpec(
            request_id=request_id,
            arrival_step=arrival,
            num_tokens=tokens,
        ),
        context=BatchRequestContext(
            request_id=request_id,
            session_id=f"session-{request_id}",
            original_index=original_index,
            input_ids=input_ids,
        ),
    )


def test_continuous_runner_joins_c_and_finishes_independently():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 3, [1]),
            make_request("B", 1, 0, 4, [5]),
            make_request("C", 2, 2, 3, [9, 10]),
        ],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    run_result = runner.run()

    assert model.calls == 5
    assert [
        (event.step, event.action, event.request_ids)
        for event in run_result.events
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
        (1, "decode", ("A", "B")),
        (2, "prefill", ("C",)),
        (2, "decode", ("A", "B", "C")),
        (2, "finish", ("A",)),
        (3, "decode", ("B", "C")),
        (3, "finish", ("B", "C")),
    ]

    result_a, result_b, result_c = run_result.results
    assert result_a.generated_token_ids == [2, 3, 4]
    assert result_b.generated_token_ids == [6, 7, 8, 9]
    assert result_c.generated_token_ids == [11, 12, 13]

    assert result_a.num_computed_tokens == 3
    assert result_b.num_computed_tokens == 4
    assert result_c.num_computed_tokens == 4

    for result in run_result.results:
        assert result.past_kv[0][0].shape[0] == 1


def test_batch_step_supports_noncontiguous_original_indices():
    model = ContinuousFakeModel()

    left = start_batch_step(
        model,
        [make_request("A", 2, 0, 3, [1]).context],
        torch.tensor([[1]], dtype=torch.long),
    )
    right = start_batch_step(
        model,
        [make_request("B", 5, 0, 3, [5]).context],
        torch.tensor([[5]], dtype=torch.long),
    )

    merged = merge_batch_step_states(
        left,
        right,
        device=torch.device("cpu"),
    )

    assert [
        context.original_index
        for context in merged.contexts
    ] == [2, 5]
    assert merged.active_indices == [0, 1]

    decode_one_step(model, merged)
    finalize_batch_step(merged)

    assert merged.results[0].generated_token_ids == [2, 3]
    assert merged.results[1].generated_token_ids == [6, 7]

def test_remove_finished_separates_global_and_local_indices():
    model = ContinuousFakeModel()
    state = start_batch_step(
        model,
        [
            make_request("A", 2, 0, 3, [1]).context,
            make_request("B", 5, 0, 3, [5]).context,
        ],
        torch.tensor(
            [[1], [5]],
            dtype=torch.long,
        ),
    )

    _remove_finished(
        state,
        finished_original_indices={5},
    )

    assert state.active_indices == [0]
    assert state.next_tokens.reshape(-1).tolist() == [2]
    assert state.results[0].past_kv is None
    assert state.results[1].past_kv is not None

def test_runner_accepts_submit_between_steps():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    runner.submit(
        request_id="A",
        session_id="session-A",
        input_ids=[1],
        num_tokens=3,
    )
    runner.submit(
        request_id="B",
        session_id="session-B",
        input_ids=[5],
        num_tokens=4,
    )

    step_0 = runner.run_step()
    step_1 = runner.run_step()

    assert [
        (event.step, event.action, event.request_ids)
        for event in step_0
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
    ]
    assert [
        (event.step, event.action, event.request_ids)
        for event in step_1
    ] == [
        (1, "decode", ("A", "B")),
    ]

    runner.submit(
        request_id="C",
        session_id="session-C",
        input_ids=[9, 10],
        num_tokens=3,
    )

    step_2 = runner.run_step()
    assert [
        (event.step, event.action, event.request_ids)
        for event in step_2
    ] == [
        (2, "prefill", ("C",)),
        (2, "decode", ("A", "B", "C")),
        (2, "finish", ("A",)),
    ]

    run_result = runner.run()

    assert model.calls == 5
    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [2, 3, 4],
        [6, 7, 8, 9],
        [11, 12, 13],
    ]


def test_runner_accepts_submit_after_idle_and_reuses_batch():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    runner.submit(
        request_id="A",
        session_id="session-A",
        input_ids=[1],
        num_tokens=1,
    )
    first_result = runner.run()

    assert first_result.results[0].generated_token_ids == [2]
    assert runner.state is None

    runner.submit(
        request_id="B",
        session_id="session-B",
        input_ids=[5],
        num_tokens=3,
    )
    step_1 = runner.run_step()

    assert [
        (event.step, event.action, event.request_ids)
        for event in step_1
    ] == [
        (1, "prefill", ("B",)),
        (1, "decode", ("B",)),
    ]

    runner.submit(
        request_id="C",
        session_id="session-C",
        input_ids=[9, 10],
        num_tokens=2,
    )
    run_result = runner.run()

    assert model.calls == 5
    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [2],
        [6, 7, 8],
        [11, 12],
    ]
    assert [
        (event.step, event.action, event.request_ids)
        for event in run_result.events[-5:]
    ] == [
        (2, "prefill", ("C",)),
        (2, "decode", ("B", "C")),
        (2, "finish", ("C",)),
        (3, "decode", ("B",)),
        (3, "finish", ("B",)),
    ]


def test_drain_finished_transfers_ownership_and_compacts_state():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    runner.submit(
        request_id="A",
        session_id="session-A",
        input_ids=[1],
        num_tokens=1,
    )
    runner.submit(
        request_id="B",
        session_id="session-B",
        input_ids=[5],
        num_tokens=3,
    )
    runner.run_step()

    completed = runner.drain_finished()

    assert len(completed) == 1
    context_a, result_a = completed[0]
    assert context_a.request_id == "A"
    assert result_a.generated_token_ids == [2]

    assert runner.finished == set()
    assert set(runner.all_results) == {"B"}
    assert [
        request.spec.request_id
        for request in runner.requests
    ] == ["B"]

    assert runner.state is not None
    assert [
        context.request_id
        for context in runner.state.contexts
    ] == ["B"]
    assert runner.state.active_indices == [0]

    events = runner.drain_events()
    assert [
        (event.step, event.action, event.request_ids)
        for event in events
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
        (0, "finish", ("A",)),
    ]
    assert runner.events == []

    runner.submit(
        request_id="C",
        session_id="session-C",
        input_ids=[9, 10],
        num_tokens=2,
    )
    assert runner.requests[-1].context.original_index == 2

    run_result = runner.run()

    assert model.calls == 4
    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [6, 7, 8],
        [11, 12],
    ]

    assert result_a.generated_token_ids == [2]
    assert set(runner.all_results) == {"B", "C"}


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

def test_cancel_active_request_preserves_other_rows():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
    )

    runner.submit("A", "session-A", [1], 3)
    runner.submit("B", "session-B", [5], 4)
    runner.run_step()

    assert runner.cancel("A") is True
    assert runner.cancel("A") is False

    completed = runner.drain_finished()
    assert len(completed) == 1

    context_a, result_a = completed[0]
    assert context_a.request_id == "A"
    assert result_a.generated_token_ids == [2]
    assert result_a.finish_reason == "cancelled"
    assert result_a.past_kv is not None

    assert runner.state is not None
    assert [
        context.request_id
        for context in runner.state.contexts
    ] == ["B"]
    assert runner.state.active_indices == [0]

    run_result = runner.run()

    assert model.calls == 4
    assert len(run_result.results) == 1
    assert run_result.results[0].generated_token_ids == [
        6, 7, 8, 9,
    ]
    assert run_result.results[0].finish_reason == "length"


def test_cancel_waiting_request_skips_prefill():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
    )

    runner.submit("A", "session-A", [1], 3)
    runner.submit("B", "session-B", [5], 4)
    runner.run_step()

    runner.submit("C", "session-C", [9, 10], 3)

    assert runner.cancel("C") is True
    assert runner.cancel("C") is False
    assert runner.cancel("missing") is False

    completed = runner.drain_finished()
    assert len(completed) == 1

    context_c, result_c = completed[0]
    assert context_c.request_id == "C"
    assert result_c.generated_token_ids == []
    assert result_c.past_kv is None
    assert result_c.num_computed_tokens == 0
    assert result_c.finish_reason == "cancelled"

    assert all(
        request.spec.request_id != "C"
        for request in runner.waiting
    )

    run_result = runner.run()

    assert model.calls == 4
    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [2, 3, 4],
        [6, 7, 8, 9],
    ]

def test_worker_publishes_cancel_without_another_forward():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=torch.device("cpu"),
    )

    runner.submit("A", "session-A", [1], 3)
    runner.run_step()
    assert model.calls == 1

    worker = ContinuousBatchWorker(runner)
    worker.cancel("A")
    worker.start()

    try:
        context, result = worker.get_completion(timeout=2)
        token_event = worker.get_token_event(timeout=2)
    finally:
        worker.close()

    assert context.request_id == "A"
    assert result.generated_token_ids == [2]
    assert result.finish_reason == "cancelled"
    assert result.past_kv is not None

    assert token_event.request_id == "A"
    assert token_event.token_id == 2
    assert token_event.phase == "prefill"

    assert model.calls == 1
    assert runner.state is None
    assert runner._has_work() is False

