from dataclasses import dataclass
from typing import Any
import torch
from squid.generate.engine import sample_next


@dataclass
class BatchRequestResult:
    generated_token_ids: list[int]
    past_kv: Any
    num_computed_tokens: int
    finish_reason: str

@dataclass
class StaticBatchResult:
    generated_steps: list[list[int]]
    past_kv: Any
    num_computed_tokens: int
    requests: list[BatchRequestResult]

@dataclass
class VariableBatchResult:
    requests: list[BatchRequestResult]


# 增加多行 KV 过滤辅助函数
def _take_batch_rows(value, rows: list[int]):
    if isinstance(value, torch.Tensor):
        return value[rows]

    if isinstance(value, tuple):
        return tuple(
            _take_batch_rows(item, rows)
            for item in value
        )

    if isinstance(value, list):
        return [
            _take_batch_rows(item, rows)
            for item in value
        ]

    return value


# 按 Batch 行切取 KV 的辅助函数
def _take_batch_row(value, row: int):
    return _take_batch_rows(value, [row])


def run_static_batch(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    initial_past_kv=None,
    position_offset: int = 0,
    eos_id: int | None = None,) -> StaticBatchResult:

    if input_ids.ndim != 2:
        raise ValueError("input_ids 必须是 [B, T]")
    if input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
        raise ValueError("Batch 和 Token 序列不能为空")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0")
    if position_offset < 0:
        raise ValueError("position_offset 不能小于 0")
    if initial_past_kv is None and position_offset != 0:
        raise ValueError("没有 past_kv 时，position_offset 必须为 0")

    batch_size, prompt_length = input_ids.shape
    num_computed_tokens = (
        position_offset + prompt_length
    )
    generated_steps = []
    active_indices = list(range(batch_size))
    request_results = [
        BatchRequestResult(
            generated_token_ids=[],
            past_kv=None,
            num_computed_tokens=num_computed_tokens,
            finish_reason="length",
        )
        for _ in range(batch_size)
    ]

    with torch.no_grad():
        logits, active_past_kv = model(
            input_ids,
            past_kv=initial_past_kv,
            use_cache=True,
            position_offset=position_offset,
        )
        position_offset += prompt_length

        for step in range(max_new_tokens):
            next_tokens = sample_next(
                logits[:, -1, :],
                temperature=0.0,
            )
            token_ids = next_tokens.reshape(-1).tolist()
            generated_steps.append(token_ids)

            for row, original_index in enumerate(active_indices):
                token_id = token_ids[row]
                request = request_results[original_index]
                request.generated_token_ids.append(token_id)

                if token_id == eos_id:
                    request.past_kv = _take_batch_row(
                        active_past_kv,
                        row,
                    )
                    request.num_computed_tokens = (
                        num_computed_tokens
                    )
                    request.finish_reason = "eos"

            if step == max_new_tokens - 1:
                break

            continuing_rows = [
                row
                for row, token_id in enumerate(token_ids)
                if token_id != eos_id
            ]

            if not continuing_rows:
                break

            if len(continuing_rows) < len(active_indices):
                next_tokens = next_tokens[continuing_rows]
                active_past_kv = _take_batch_rows(
                    active_past_kv,
                    continuing_rows,
                )
                active_indices = [
                    active_indices[row]
                    for row in continuing_rows
                ]

            logits, active_past_kv = model(
                next_tokens,
                past_kv=active_past_kv,
                use_cache=True,
                position_offset=position_offset,
            )
            position_offset += 1
            num_computed_tokens += 1

    for row, original_index in enumerate(active_indices):
        request = request_results[original_index]

        if request.past_kv is None:
            request.past_kv = _take_batch_row(
                active_past_kv,
                row,
            )
            request.num_computed_tokens = (
                num_computed_tokens
            )

    return StaticBatchResult(
        generated_steps=generated_steps,
        past_kv=active_past_kv,
        num_computed_tokens=num_computed_tokens,
        requests=request_results,
    )

def _stack_batch_values(values):
    if not values:
        raise ValueError("Batch 输入不能为空")

    first = values[0]

    if isinstance(first, torch.Tensor):
        expected_shape = first.shape[1:]

        if any(
            value.shape[1:] != expected_shape
            for value in values
        ):
            raise ValueError("除 Batch 维外，张量形状必须一致")

        return torch.cat(values, dim=0)


    if isinstance(first, tuple):
        return tuple(
            _stack_batch_values([
                value[index]
                for value in values
            ])
            for index in range(len(first))
        )

    if isinstance(first, list):
        return [
            _stack_batch_values([
                value[index]
                for value in values
            ])
            for index in range(len(first))
        ]

    return list(values)


def stack_past_kv(entries):
    if not entries:
        raise ValueError("entries 不能为空")

    return _stack_batch_values([
        entry.past_kv
        for entry in entries
    ])

def run_variable_batch(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    initial_past_kv,
    position_offsets: list[int],
    history_mask: torch.Tensor,
    eos_id: int | None = None,
) -> VariableBatchResult:

    if input_ids.ndim != 2:
        raise ValueError("input_ids 必须是 [B, T]")
    if input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
        raise ValueError("Batch 和 Token 序列不能为空")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0")
    if initial_past_kv is None:
        raise ValueError("变长 Batch 需要提供 initial_past_kv")
    if history_mask is None:
        raise ValueError("变长 Batch 需要提供 history_mask")

    batch_size, input_length = input_ids.shape

    if len(position_offsets) != batch_size:
        raise ValueError("position_offsets 必须覆盖每个 Batch 行")
    if any(offset < 0 for offset in position_offsets):
        raise ValueError("position_offsets 不能小于 0")
    if history_mask.ndim != 2 or history_mask.shape[0] != batch_size:
        raise ValueError("history_mask 的 Batch 维必须与输入一致")

    request_results = [
        BatchRequestResult(
            generated_token_ids=[],
            past_kv = None,
            num_computed_tokens=(offset + input_length),
            finish_reason="length",
        )
        for offset in position_offsets
    ]

    active_indices = list(range(batch_size))
    active_position_offsets = [
        offset + input_length for offset in position_offsets
    ]

    with torch.no_grad():
        logits, past_kv = model(
            input_ids,
            past_kv=initial_past_kv,
            use_cache=True,
            position_offsets = position_offsets,
            history_mask = history_mask,
        )

        active_history_mask = torch.cat([
            history_mask,
            torch.ones(
                (batch_size, input_length),
                dtype=torch.bool,
                device=input_ids.device,
            ),

        ], dim = 1)

        for step in range(max_new_tokens):
            next_tokens = sample_next(
                logits[:, -1, :],
                temperature=0.0,
            )
            token_ids = next_tokens.reshape(-1).tolist()

            for row, original_index in enumerate(active_indices):
                token_id = token_ids[row]
                request = request_results[original_index]
                request.generated_token_ids.append(token_id)

                if token_id == eos_id:
                    request.past_kv = _take_batch_row(
                        past_kv,
                        row,
                    )
                    request.finish_reason = "eos"

            if step == max_new_tokens - 1:
                break

            continuing_rows = [
                row for row, token_id in enumerate(token_ids) if token_id != eos_id
            ]

            if not continuing_rows:
                break

            if len(continuing_rows) < len(active_indices):
                next_tokens = next_tokens[continuing_rows]
                past_kv = _take_batch_row(
                    past_kv, continuing_rows
                )

                active_indices = [
                    active_indices[row] for row in continuing_rows
                ]

                active_history_mask = active_history_mask[
                    continuing_rows
                ]

            logits, past_kv = model(
                next_tokens,
                past_kv = past_kv,
                use_cache = True,
                position_offsets = active_position_offsets,
                history_mask = active_history_mask,
            )

            active_position_offsets = [
                offset + 1
                for offset in active_position_offsets
            ]

            active_history_mask = torch.cat([
                active_history_mask,
                torch.ones(
                    (len(active_indices), 1),
                    dtype=torch.bool,
                    device=input_ids.device,
                ),
            ], dim=1)

            for original_index in active_indices:
                request_results[original_index].num_computed_tokens += 1

    for row, original_index in enumerate(active_indices):
        request = request_results[original_index]

        if request.past_kv is None:
            request.past_kv = _take_batch_row(
                past_kv, row
            )

    return VariableBatchResult(requests=request_results)


