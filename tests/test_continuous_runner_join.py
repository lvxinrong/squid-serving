import torch
from squid_serving.batch_step import (
    decode_one_step,
    finalize_batch_step,
    merge_batch_step_states,
    start_batch_step,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
    _remove_finished,
)
from continuous_runner_support import ContinuousFakeModel, make_request
from squid_serving.block_manager import BlockManager
from squid_serving.paged_kv import PagedKVStore
import pytest

from squid_serving.block_manager import (
    BlockPoolExhausted,
)



def test_joined_request_first_token_eos_skips_decode():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 3, [1]),
            make_request("B", 1, 0, 4, [5]),
            make_request("C", 2, 2, 3, [14]),
        ],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    run_result = runner.run(eos_id=15)
    result_a, result_b, result_c = run_result.results

    assert result_a.generated_token_ids == [2, 3, 4]
    assert result_b.generated_token_ids == [6, 7, 8, 9]
    assert result_c.generated_token_ids == [15]
    assert result_c.finish_reason == "eos"
    assert result_c.num_computed_tokens == 1
    assert result_c.past_kv is not None
    assert model.calls == 5

    assert [
        (event.step, event.action, event.request_ids)
        for event in run_result.events
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
        (1, "decode", ("A", "B")),
        (2, "prefill", ("C",)),
        (2, "decode", ("A", "B")),
        (2, "finish", ("A", "C")),
        (3, "decode", ("B",)),
        (3, "finish", ("B",)),
    ]


def test_joined_request_length_one_stops_after_prefill():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 3, [1]),
            make_request("B", 1, 0, 4, [5]),
            make_request("C", 2, 2, 1, [9, 10]),
        ],
        device=torch.device("cpu"),
        max_batch_size=3,
    )

    run_result = runner.run()
    result_a, result_b, result_c = run_result.results

    assert result_a.generated_token_ids == [2, 3, 4]
    assert result_b.generated_token_ids == [6, 7, 8, 9]

    assert result_c.generated_token_ids == [11]
    assert result_c.finish_reason == "length"
    assert result_c.num_computed_tokens == 2
    assert result_c.past_kv is not None
    assert result_c.past_kv[0][0].shape[0] == 1
    assert model.calls == 5

    assert [
        (event.step, event.action, event.request_ids)
        for event in run_result.events
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
        (1, "decode", ("A", "B")),
        (2, "prefill", ("C",)),
        (2, "decode", ("A", "B")),
        (2, "finish", ("A", "C")),
        (3, "decode", ("B",)),
        (3, "finish", ("B",)),
    ]


def test_join_decode_strategy_comparison_preserves_results():
    # 当前策略：C 在到达当步 Prefill 后，立即参与合并 Decode。
    immediate_model = ContinuousFakeModel()
    immediate_runner = ContinuousBatchRunner(
        model=immediate_model,
        requests=[
            make_request("A", 0, 0, 3, [1]),
            make_request("B", 1, 0, 4, [5]),
            make_request("C", 2, 2, 3, [9, 10]),
        ],
        device=torch.device("cpu"),
        max_batch_size=3,
    )
    immediate_run = immediate_runner.run()
    immediate_token_events = (
        immediate_runner.drain_token_events()
    )

    # 对照策略：旧 A/B 先执行 step 2 Decode，
    # C 随后 Prefill，下一调度步才参与 Decode。
    deferred_model = ContinuousFakeModel()
    contexts_ab = [
        make_request("A", 0, 0, 3, [1]).context,
        make_request("B", 1, 0, 4, [5]).context,
    ]
    context_c = make_request(
        "C",
        2,
        2,
        3,
        [9, 10],
    ).context

    deferred_state = start_batch_step(
        deferred_model,
        contexts_ab,
        torch.tensor(
            [[1], [5]],
            dtype=torch.long,
        ),
    )

    # step 1：A/B Decode。
    decode_one_step(deferred_model, deferred_state)

    # step 2：先推进旧 A/B，再 Prefill C。
    decode_one_step(deferred_model, deferred_state)
    state_c = start_batch_step(
        deferred_model,
        [context_c],
        torch.tensor(
            [[9, 10]],
            dtype=torch.long,
        ),
    )
    deferred_state = merge_batch_step_states(
        deferred_state,
        state_c,
        device=torch.device("cpu"),
    )

    # A 已达到 3 个 Token，step 3 前退出。
    _remove_finished(deferred_state, {0})

    # step 3：B/C Decode；B 达到 4 个 Token 后退出。
    decode_one_step(deferred_model, deferred_state)
    _remove_finished(deferred_state, {1})

    # step 4：只有 C 继续 Decode。
    decode_one_step(deferred_model, deferred_state)
    finalize_batch_step(deferred_state)

    # 两种策略必须得到相同的每请求输出、停止原因和计算数量。
    for immediate_result, deferred_result in zip(
        immediate_run.results,
        deferred_state.results,
    ):
        assert deferred_result.generated_token_ids == (
            immediate_result.generated_token_ids
        )
        assert deferred_result.finish_reason == (
            immediate_result.finish_reason
        )
        assert deferred_result.num_computed_tokens == (
            immediate_result.num_computed_tokens
        )

    immediate_steps = {
        "A": [],
        "B": [],
        "C": [],
    }
    for event in immediate_token_events:
        immediate_steps[event.request_id].append(event.step)

    deferred_steps = {
        "A": [0, 1, 2],
        "B": [0, 1, 2, 3],
        "C": [2, 3, 4],
    }

    assert immediate_steps == {
        "A": [0, 1, 2],
        "B": [0, 1, 2, 3],
        "C": [2, 2, 3],
    }

    # 两种策略的 C 都在到达 step 2 产生首 Token，TTFT 相同。
    assert immediate_steps["C"][0] - 2 == 0
    assert deferred_steps["C"][0] - 2 == 0

    # 调度步口径的平均 Token 间隔：
    # 同轮 Decode 的 C 在 step 2 连续产生两个 Token。
    immediate_c_tpot = (
        immediate_steps["C"][-1]
        - immediate_steps["C"][0]
    ) / 2
    deferred_c_tpot = (
        deferred_steps["C"][-1]
        - deferred_steps["C"][0]
    ) / 2

    assert immediate_c_tpot == 0.5
    assert deferred_c_tpot == 1.0

    # 同轮策略少一次 Forward；延后策略换取统一的准入节奏。
    assert immediate_model.calls == 5
    assert deferred_model.calls == 6


def test_runner_enforces_max_batch_size_before_admitting_c():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 3, [1]),
            make_request("B", 1, 0, 4, [5]),
            make_request("C", 2, 0, 3, [9, 10]),
        ],
        device=torch.device("cpu"),
        max_batch_size=2,
    )

    run_result = runner.run()

    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [2, 3, 4],
        [6, 7, 8, 9],
        [11, 12, 13],
    ]

    assert [
        (event.step, event.action, event.request_ids)
        for event in run_result.events
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
        (1, "decode", ("A", "B")),
        (2, "decode", ("A", "B")),
        (2, "finish", ("A",)),
        (3, "prefill", ("C",)),
        (3, "decode", ("B", "C")),
        (3, "finish", ("B",)),
        (4, "decode", ("C",)),
        (4, "finish", ("C",)),
    ]

    # C 在 step 0 已到达，但必须等 A 释放 Batch 位置。
    assert run_result.results[2].generated_token_ids == [
        11, 12, 13,
    ]
    assert model.calls == 6


def test_runner_chunks_join_when_step_token_budget_is_full():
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
        max_tokens_per_step=4,
    )

    run_result = runner.run()

    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [2, 3, 4],
        [6, 7, 8, 9],
        [11, 12, 13],
    ]

    events = [
        (
            event.step,
            event.action,
            event.request_ids,
            event.input_tokens,
        )
        for event in run_result.events
    ]
    assert events == [
        (0, "prefill", ("A", "B"), 2),
        (0, "decode", ("A", "B"), 0),
        (1, "decode", ("A", "B"), 2),
        (2, "prefill", ("C",), 1),
        (2, "decode", ("A", "B"), 2),
        (2, "finish", ("A",), 0),
        (3, "prefill", ("C",), 1),
        (3, "decode", ("B", "C"), 2),
        (3, "finish", ("B",), 0),
        (4, "decode", ("C",), 1),
        (4, "finish", ("C",), 0),
    ]


    for step in range(5):
        used = sum(
            event.input_tokens
            for event in run_result.events
            if event.step == step
        )
        assert used <= 4

    # C 的 Prompt 被拆成 1 + 1，跨 step 2、3 执行。
    # 分块比原来的整段等待多一次 Forward，但 C 更早开始计算，
    # 且每步输入 Token 都不超过预算 4。
    assert model.calls == 7


def test_token_budget_limits_initial_prefill_batch():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 1, [1]),
            make_request("B", 1, 0, 1, [5]),
        ],
        device=torch.device("cpu"),
        max_batch_size=2,
        max_tokens_per_step=1,
    )

    run_result = runner.run()

    assert [
        result.generated_token_ids
        for result in run_result.results
    ] == [
        [2],
        [6],
    ]

    assert [
        (
            event.step,
            event.action,
            event.request_ids,
            event.input_tokens,
        )
        for event in run_result.events
    ] == [
        (0, "prefill", ("A",), 1),
        (0, "decode", ("A",), 0),
        (0, "finish", ("A",), 0),
        (1, "prefill", ("B",), 1),
        (1, "decode", ("B",), 0),
        (1, "finish", ("B",), 0),
    ]

    assert model.calls == 2

def test_runner_chunked_prefill_progresses_across_steps():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request(
                "A",
                0,
                0,
                1,
                [1, 2, 3, 4, 5],
            ),
        ],
        device=torch.device("cpu"),
        max_batch_size=1,
        max_tokens_per_step=2,
    )

    step_0 = runner.run_step()
    assert [
        (event.step, event.action, event.input_tokens)
        for event in step_0
    ] == [(0, "prefill", 2)]
    assert runner.chunked_prefill.next_index == 2
    assert runner.drain_token_events() == ()

    step_1 = runner.run_step()
    assert [
        (event.step, event.action, event.input_tokens)
        for event in step_1
    ] == [(1, "prefill", 2)]
    assert runner.chunked_prefill.next_index == 4
    assert runner.drain_token_events() == ()

    step_2 = runner.run_step()
    assert [
        (event.step, event.action, event.input_tokens)
        for event in step_2
    ] == [
        (2, "prefill", 1),
        (2, "decode", 0),
        (2, "finish", 0),
    ]

    token_events = runner.drain_token_events()
    assert [
        (event.step, event.token_id, event.phase)
        for event in token_events
    ] == [(2, 6, "prefill")]

    run_result = runner.run()
    assert run_result.results[0].generated_token_ids == [6]
    assert run_result.results[0].num_computed_tokens == 5
    assert run_result.results[0].past_kv is not None
    assert runner.chunked_prefill is None
    assert model.calls == 3

def test_chunked_prefill_interleaves_with_active_decode():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 4, [1]),
            make_request(
                "B",
                1,
                1,
                3,
                [9, 10, 11, 12, 13],
            ),
        ],
        device=torch.device("cpu"),
        max_batch_size=2,
        max_tokens_per_step=4,
    )

    run_result = runner.run()

    result_a, result_b = run_result.results
    assert result_a.generated_token_ids == [2, 3, 4, 5]
    assert result_b.generated_token_ids == [14, 15, 0]
    assert result_a.num_computed_tokens == 4
    assert result_b.num_computed_tokens == 7

    events = [
        (
            event.step,
            event.action,
            event.request_ids,
            event.input_tokens,
        )
        for event in run_result.events
    ]
    assert events == [
        (0, "prefill", ("A",), 1),
        (0, "decode", ("A",), 0),
        (1, "prefill", ("B",), 2),
        (1, "decode", ("A",), 1),
        (2, "prefill", ("B",), 2),
        (2, "decode", ("A",), 1),
        (3, "prefill", ("B",), 1),
        (3, "decode", ("A", "B"), 2),
        (3, "finish", ("A",), 0),
        (4, "decode", ("B",), 1),
        (4, "finish", ("B",), 0),
    ]

    for step in range(5):
        used = sum(
            event.input_tokens
            for event in run_result.events
            if event.step == step
        )
        assert used <= 4

    token_steps = {
        "A": [],
        "B": [],
    }
    for event in runner.drain_token_events():
        token_steps[event.request_id].append(event.step)

    # B 的三次 Prefill 没有阻塞 A 的 Decode。
    assert token_steps["A"] == [0, 1, 2, 3]
    assert token_steps["B"] == [3, 3, 4]
    assert model.calls == 8

def test_cancel_chunked_prefill_releases_progress():
    model = ContinuousFakeModel()
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request(
                "A",
                0,
                0,
                3,
                [1, 2, 3, 4, 5],
            ),
        ],
        device=torch.device("cpu"),
        max_batch_size=1,
        max_tokens_per_step=2,
    )

    runner.run_step()
    assert runner.chunked_prefill.next_index == 2
    assert model.calls == 1

    assert runner.cancel("A") is True
    assert runner.chunked_prefill is None
    assert runner.waiting == []
    assert runner.state is None

    completed = runner.drain_finished()
    assert len(completed) == 1

    context, result = completed[0]
    assert context.request_id == "A"
    assert result.generated_token_ids == []
    assert result.num_computed_tokens == 2
    assert result.finish_reason == "cancelled"
    assert result.past_kv is not None

    assert runner._has_work() is False
    assert model.calls == 1


def test_paged_chunked_prefill_uses_store_and_releases():
    model = ContinuousFakeModel()
    manager = BlockManager(
        num_blocks=3,
        block_size=2,
    )
    store = PagedKVStore(manager)
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request(
                "A",
                0,
                0,
                1,
                [1, 2, 3, 4, 5],
            ),
        ],
        device=torch.device("cpu"),
        max_batch_size=1,
        max_tokens_per_step=2,
        paged_kv_store=store,
    )

    runner.run_step()
    assert runner.chunked_prefill.next_index == 2
    assert runner.chunked_prefill.past_kv is None
    assert store.valid_token_count("A") == 2
    assert manager.block_table("A") == (0,)

    runner.run_step()
    assert runner.chunked_prefill.next_index == 4
    assert store.valid_token_count("A") == 4
    assert manager.block_table("A") == (0, 1)

    runner.run_step()
    assert runner.chunked_prefill is None
    assert manager.free_block_count == 3

    run_result = runner.run()
    result = run_result.results[0]
    assert result.generated_token_ids == [6]
    assert result.num_computed_tokens == 5
    assert result.past_kv is not None
    assert model.calls == 3


def test_cancel_paged_chunked_prefill_releases_blocks():
    model = ContinuousFakeModel()
    manager = BlockManager(
        num_blocks=3,
        block_size=2,
    )
    store = PagedKVStore(manager)
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request(
                "A",
                0,
                0,
                3,
                [1, 2, 3, 4, 5],
            ),
        ],
        device=torch.device("cpu"),
        max_batch_size=1,
        max_tokens_per_step=2,
        paged_kv_store=store,
    )

    runner.run_step()
    assert store.valid_token_count("A") == 2
    assert manager.free_block_count == 2

    assert runner.cancel("A") is True
    assert runner.chunked_prefill is None
    assert manager.free_block_count == 3

    completed = runner.drain_finished()
    assert len(completed) == 1

    _, result = completed[0]
    assert result.num_computed_tokens == 2
    assert result.finish_reason == "cancelled"
    assert result.past_kv[0][0].shape[2] == 2


def test_paged_chunked_prefill_preserves_active_decode_schedule():
    def make_runner(store=None):
        return ContinuousBatchRunner(
            model=ContinuousFakeModel(),
            requests=[
                make_request("A", 0, 0, 4, [1]),
                make_request(
                    "B",
                    1,
                    1,
                    3,
                    [9, 10, 11, 12, 13],
                ),
            ],
            device=torch.device("cpu"),
            max_batch_size=2,
            max_tokens_per_step=4,
            paged_kv_store=store,
        )

    baseline_runner = make_runner()
    baseline_result = baseline_runner.run()
    baseline_tokens = baseline_runner.drain_token_events()

    manager = BlockManager(
        num_blocks=6,
        block_size=2,
    )
    store = PagedKVStore(manager)
    paged_runner = make_runner(store)
    paged_result = paged_runner.run()
    paged_tokens = paged_runner.drain_token_events()

    assert paged_result.events == baseline_result.events
    assert paged_tokens == baseline_tokens
    assert manager.free_block_count == 6

    for paged, baseline in zip(
        paged_result.results,
        baseline_result.results,
    ):
        assert paged.generated_token_ids == (
            baseline.generated_token_ids
        )
        assert paged.num_computed_tokens == (
            baseline.num_computed_tokens
        )
        assert paged.finish_reason == (
            baseline.finish_reason
        )

def test_cancel_active_paged_request_releases_sequence():
    model = ContinuousFakeModel()
    manager = BlockManager(
        num_blocks=2,
        block_size=2,
    )
    store = PagedKVStore(manager)
    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request(
                "A",
                0,
                0,
                4,
                [1],
            ),
        ],
        device=torch.device("cpu"),
        max_batch_size=1,
        paged_kv_store=store,
    )

    runner.run_step()
    assert store.valid_token_count("A") == 1
    assert manager.free_block_count == 1

    runner.run_step()
    assert store.valid_token_count("A") == 2
    assert manager.free_block_count == 1

    assert runner.cancel("A") is True
    assert runner.state is None
    assert manager.free_block_count == 2

    completed = runner.drain_finished()
    assert len(completed) == 1

    _, result = completed[0]
    assert result.num_computed_tokens == 2
    assert result.finish_reason == "cancelled"
    assert result.past_kv is not None

def test_paged_normal_join_matches_continuous_baseline():
    def make_runner(store=None):
        return ContinuousBatchRunner(
            model=ContinuousFakeModel(),
            requests=[
                make_request("A", 0, 0, 3, [1]),
                make_request("B", 1, 1, 3, [5]),
            ],
            device=torch.device("cpu"),
            max_batch_size=2,
            paged_kv_store=store,
        )

    baseline_runner = make_runner()
    baseline = baseline_runner.run()
    baseline_tokens = baseline_runner.drain_token_events()

    manager = BlockManager(
        num_blocks=4,
        block_size=2,
    )
    store = PagedKVStore(manager)

    paged_runner = make_runner(store)
    paged = paged_runner.run()
    paged_tokens = paged_runner.drain_token_events()

    assert paged.events == baseline.events
    assert paged_tokens == baseline_tokens
    assert manager.free_block_count == 4

    for actual, expected in zip(
        paged.results,
        baseline.results,
    ):
        assert actual.generated_token_ids == (
            expected.generated_token_ids
        )
        assert actual.num_computed_tokens == (
            expected.num_computed_tokens
        )
        assert actual.finish_reason == (
            expected.finish_reason
        )


def test_paged_initial_batch_first_token_eos_preserves_rows():
    model = ContinuousFakeModel()
    manager = BlockManager(
        num_blocks=4,
        block_size=2,
    )
    store = PagedKVStore(manager)

    runner = ContinuousBatchRunner(
        model=model,
        requests=[
            make_request("A", 0, 0, 3, [1]),
            make_request("B", 1, 0, 3, [5]),
        ],
        device=torch.device("cpu"),
        max_batch_size=2,
        paged_kv_store=store,
    )

    run_result = runner.run(eos_id=2)
    result_a, result_b = run_result.results

    assert result_a.generated_token_ids == [2]
    assert result_a.finish_reason == "eos"
    assert result_a.num_computed_tokens == 1

    assert result_b.generated_token_ids == [6, 7, 8]
    assert result_b.finish_reason == "length"
    assert result_b.num_computed_tokens == 3

    assert model.calls == 3
    assert manager.free_block_count == 4


def test_paged_initial_prefill_capacity_failure_cleans_batch():
    manager = BlockManager(
        num_blocks=1,
        block_size=2,
    )
    store = PagedKVStore(manager)

    runner = ContinuousBatchRunner(
        model=ContinuousFakeModel(),
        requests=[
            make_request("A", 0, 0, 3, [1, 2]),
            make_request("B", 1, 0, 3, [5, 6]),
        ],
        device=torch.device("cpu"),
        max_batch_size=2,
        paged_kv_store=store,
    )

    with pytest.raises(BlockPoolExhausted):
        runner.run_step()

    assert manager.free_block_count == 1
    assert store._lengths == {}

    with pytest.raises(KeyError):
        manager.block_table("A")
    with pytest.raises(KeyError):
        manager.block_table("B")
