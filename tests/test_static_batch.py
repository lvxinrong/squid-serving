import pytest
import torch

from squid_serving.batch_runtime import run_static_batch
from squid_serving.runtime import run_generation


class BatchFakeModel:
    def __init__(self):
        self.calls = 0
        self.batch_sizes = []
        self.past_values = []
        self.position_offsets = []

    def __call__(
        self,
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offset=0,
    ):
        assert use_cache is True

        self.past_values.append(past_kv)
        self.position_offsets.append(position_offset)
        self.calls += 1
        batch_size = input_ids.shape[0]
        self.batch_sizes.append(batch_size)
        logits = torch.zeros(batch_size, 1, 16)

        for row in range(batch_size):
            next_id = (input_ids[row, -1].item() + 1) % 16
            logits[row, 0, next_id] = 1.0

        num_computed_tokens = (
            position_offset + input_ids.shape[1]
        )
        return logits, num_computed_tokens


def test_static_batch_matches_serial_generation():
    model = BatchFakeModel()
    input_a = torch.tensor([[1, 2, 3]])
    input_b = torch.tensor([[5, 6, 7]])
    max_new_tokens = 4

    serial_results = [
        run_generation(
            model,
            input_a,
            max_new_tokens=max_new_tokens,
            eos_id=None,
        ),
        run_generation(
            model,
            input_b,
            max_new_tokens=max_new_tokens,
            eos_id=None,
        ),
    ]
    assert model.calls == 8

    model.calls = 0
    batch_result = run_static_batch(
        model,
        torch.cat([input_a, input_b], dim=0),
        max_new_tokens,
    )

    assert model.calls == 4
    assert batch_result.generated_steps == [
        [4, 8],
        [5, 9],
        [6, 10],
        [7, 11],
    ]

    serial_steps = [
        [
            result.generated_token_ids[step]
            for result in serial_results
        ]
        for step in range(max_new_tokens)
    ]

    assert batch_result.generated_steps == serial_steps
    assert batch_result.num_computed_tokens == 6
    assert batch_result.past_kv == 6

    for result in serial_results:
        assert result.num_computed_tokens == 6


def test_static_batch_with_single_row_matches_runtime():
    model = BatchFakeModel()
    input_ids = torch.tensor([[1, 2, 3]])

    serial_result = run_generation(
        model,
        input_ids,
        max_new_tokens=3,
        eos_id=None,
    )
    assert model.calls == 3

    model.calls = 0
    batch_result = run_static_batch(
        model,
        input_ids,
        max_new_tokens=3,
    )

    assert model.calls == 3
    assert batch_result.generated_steps == [
        [serial_result.generated_token_ids[step]]
        for step in range(3)
    ]
    assert batch_result.num_computed_tokens == (
        serial_result.num_computed_tokens
    )


def test_static_batch_rejects_zero_max_new_tokens():
    with pytest.raises(
        ValueError,
        match="max_new_tokens 必须大于 0",
    ):
        run_static_batch(
            BatchFakeModel(),
            torch.tensor([[1, 2, 3]]),
            max_new_tokens=0,
        )

def test_static_batch_exposes_per_request_results():
    model = BatchFakeModel()

    result = run_static_batch(
        model,
        torch.tensor([
            [1, 2, 3],
            [5, 6, 7],
        ]),
        max_new_tokens=2,
    )

    assert len(result.requests) == 2

    assert result.requests[0].generated_token_ids == [4, 5]
    assert result.requests[1].generated_token_ids == [8, 9]

    assert result.requests[0].finish_reason == "length"
    assert result.requests[1].finish_reason == "length"

    assert result.requests[0].num_computed_tokens == 4
    assert result.requests[1].num_computed_tokens == 4

    assert result.requests[0].past_kv == 4
    assert result.requests[1].past_kv == 4


def test_static_batch_eos_only_stops_finished_row():
    model = BatchFakeModel()
    input_a = torch.tensor([[1, 2, 4]])
    input_b = torch.tensor([[5, 6, 7]])

    serial_a = run_generation(
        model,
        input_a,
        max_new_tokens=3,
        eos_id=5,
    )
    serial_b = run_generation(
        model,
        input_b,
        max_new_tokens=3,
        eos_id=5,
    )

    assert serial_a.generated_token_ids == [5]
    assert serial_a.finish_reason == "eos"
    assert serial_a.num_computed_tokens == 3

    assert serial_b.generated_token_ids == [8, 9, 10]
    assert serial_b.finish_reason == "length"
    assert serial_b.num_computed_tokens == 5

    model.calls = 0
    model.batch_sizes = []

    batch_result = run_static_batch(
        model,
        torch.cat([input_a, input_b], dim=0),
        max_new_tokens=3,
        eos_id=5,
    )

    assert model.calls == 3
    assert model.batch_sizes == [2, 1, 1]

    result_a, result_b = batch_result.requests

    assert result_a.generated_token_ids == [5]
    assert result_a.finish_reason == "eos"
    assert result_a.num_computed_tokens == 3
    assert result_a.past_kv == 3

    assert result_b.generated_token_ids == [8, 9, 10]
    assert result_b.finish_reason == "length"
    assert result_b.num_computed_tokens == 5
    assert result_b.past_kv == 5

def test_static_batch_supports_shared_past_kv_and_position_offset():
    model = BatchFakeModel()
    input_a = torch.tensor([[1, 2, 3]])
    input_b = torch.tensor([[5, 6, 7]])

    serial_results = [
        run_generation(
            model,
            input_a,
            max_new_tokens=2,
            eos_id=None,
            past_kv=10,
            position_offset=10,
        ),
        run_generation(
            model,
            input_b,
            max_new_tokens=2,
            eos_id=None,
            past_kv=10,
            position_offset=10,
        ),
    ]

    model.calls = 0
    batch_result = run_static_batch(
        model,
        torch.cat([input_a, input_b], dim=0),
        max_new_tokens=2,
        initial_past_kv=10,
        position_offset=10,
    )

    assert model.calls == 2

    for index, serial_result in enumerate(serial_results):
        batch_request = batch_result.requests[index]

        assert batch_request.generated_token_ids == (
            serial_result.generated_token_ids
        )
        assert batch_request.num_computed_tokens == 14
        assert batch_request.num_computed_tokens == (
            serial_result.num_computed_tokens
        )
        assert batch_request.past_kv == 14


def test_static_batch_rejects_offset_without_past_kv():
    with pytest.raises(
        ValueError,
        match="没有 past_kv",
    ):
        run_static_batch(
            BatchFakeModel(),
            torch.tensor([[1, 2, 3]]),
            max_new_tokens=2,
            initial_past_kv=None,
            position_offset=1,
        )

def test_static_batch_forwards_initial_past_kv_to_prefill():
    model = BatchFakeModel()
    initial_past_kv = object()

    run_static_batch(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=2,
        initial_past_kv=initial_past_kv,
        position_offset=3,
    )

    assert model.past_values[0] is initial_past_kv
    assert model.position_offsets == [3, 6]

