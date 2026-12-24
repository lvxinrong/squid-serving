import torch
from squid_serving.scheduler.continuous_runner import ContinuousBatchRunner
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)
from continuous_runner_support import ContinuousFakeModel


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
