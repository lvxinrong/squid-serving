import torch
from squid_serving.batch_step import (
    decode_one_step,
    finalize_batch_step,
    merge_batch_step_states,
    start_batch_step, start_chunked_batch_step,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
    _remove_finished,
)
from continuous_runner_support import ContinuousFakeModel, make_request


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


def test_chunked_prefill_matches_full_prefill():
    context = make_request(
        "C",
        0,
        0,
        3,
        [9, 10, 11, 12],
    ).context
    input_ids = torch.tensor(
        [[9, 10, 11, 12]],
        dtype=torch.long,
    )

    full_model = ContinuousFakeModel()
    full_state = start_batch_step(
        full_model,
        [context],
        input_ids,
    )

    assert full_model.calls == 1
    assert full_state.results[0].generated_token_ids == [13]
    assert full_state.results[0].num_computed_tokens == 4

    for chunk_size in (1, 2, 3, 4, 6):
        chunked_model = ContinuousFakeModel()
        chunked_state = start_chunked_batch_step(
            chunked_model,
            context,
            input_ids,
            chunk_size=chunk_size,
        )

        expected_calls = (
            input_ids.shape[1] + chunk_size - 1
        ) // chunk_size
        assert chunked_model.calls == expected_calls

        chunked_result = chunked_state.results[0]
        full_result = full_state.results[0]

        assert chunked_result.generated_token_ids == [13]
        assert chunked_result.generated_token_ids == (
            full_result.generated_token_ids
        )
        assert chunked_result.num_computed_tokens == 4
        assert chunked_state.position_offsets == [4]
        assert chunked_state.history_mask.tolist() == [
            [True, True, True, True]
        ]

        for chunked_layer, full_layer in zip(
            chunked_state.past_kv,
            full_state.past_kv,
        ):
            for chunked_tensor, full_tensor in zip(
                chunked_layer,
                full_layer,
            ):
                torch.testing.assert_close(
                    chunked_tensor,
                    full_tensor,
                )
