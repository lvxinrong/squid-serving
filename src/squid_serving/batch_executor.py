from dataclasses import dataclass
from typing import Any

import torch
from squid_serving.batch_types import BatchRequestContext
from squid_serving.batch_padding import (
    pad_past_kv_left,
    remove_left_padding,
)
from squid_serving.cache import (
    CacheManager,
    CacheReuse,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from squid_serving.batch_runtime import (
    BatchRequestResult,
    run_static_batch,
    run_variable_batch,
    stack_past_kv,
)
from squid.generate.engine import sample_next





@dataclass
class PreparedBatch:
    contexts: list[BatchRequestContext]
    input_ids: torch.Tensor | None
    initial_past_kv: Any
    position_offset: int | None
    position_offsets: list[int] | None
    history_mask: torch.Tensor | None
    pad_lengths: list[int]
    reuses: list[CacheReuse]
    device: torch.device


@dataclass
class StagedBatchResult:
    requests: list[BatchRequestResult]
    pad_lengths: list[int]


def prepare_batch(
        device: torch.device,
        cache_manager: CacheManager,
        contexts: list[BatchRequestContext],
) -> PreparedBatch:
    if not contexts:
        raise ValueError("Batch 请求不能为空")

    for index, context in enumerate(contexts):
        if context.original_index != index:
            raise ValueError("original_index 必须连续且与传入顺序一致")

    entries = [cache_manager.get(context.session_id) for context in contexts]

    reuses = [
        resolve_cache_reuse(
            entry,
            context.input_ids,
        )
        for entry, context in zip(entries, contexts)
    ]

    position_offsets = [
        reuse.position_offset
        for reuse in reuses
    ]
    unique_offsets = set(position_offsets)


    has_cache = [
        entry is not None and entry.past_kv is not None
        for entry in entries
    ]

    if any(has_cache) and not all(has_cache):
        raise ValueError("当前不支持缓存与非缓存请求混合组批")

    history_mask = None
    pad_lengths = [0] * len(contexts)

    if all(has_cache) and len(unique_offsets) > 1:
        initial_past_kv, history_mask = pad_past_kv_left(
            entries,
            device=device,
        )
        max_offset = max(unique_offsets)
        pad_lengths = [
            max_offset - offset
            for offset in position_offsets
        ]
    else:
        initial_past_kv = (
            stack_past_kv(entries)
            if all(has_cache)
            else None
        )


    input_lengths = {
        len(reuse.input_ids)
        for reuse in reuses
    }

    input_ids = (
        torch.tensor(
            [reuse.input_ids for reuse in reuses],
            dtype=torch.long,
            device=device,
        )
        if len(input_lengths) == 1
        else None
    )


    return PreparedBatch(
        contexts=contexts,
        input_ids=input_ids,
        initial_past_kv=initial_past_kv,
        position_offset=(
            next(iter(unique_offsets))
            if len(unique_offsets) == 1
            else None
        ),
        position_offsets=(
            position_offsets
            if len(unique_offsets) > 1
            else None
        ),
        history_mask=history_mask,
        pad_lengths=pad_lengths,
        reuses=reuses,
        device=device,
    )



def execute_batch(
        model,
        prepared: PreparedBatch,
        max_new_tokens: int,
        eos_id: int | None = None,
):

    if prepared.input_ids is None:
        return run_staged_batch(
            model,
            prepared.reuses,
            max_new_tokens=max_new_tokens,
            eos_id=eos_id,
            device=prepared.device,
        )

    if prepared.position_offsets is not None:
        return run_variable_batch(
            model,
            prepared.input_ids,
            max_new_tokens=max_new_tokens,
            initial_past_kv=prepared.initial_past_kv,
            position_offsets=prepared.position_offsets,
            history_mask=prepared.history_mask,
            eos_id=eos_id,
        )

    return run_static_batch(
        model,
        prepared.input_ids,
        max_new_tokens,
        initial_past_kv=prepared.initial_past_kv,
        position_offset=prepared.position_offset,
        eos_id=eos_id,
    )



def commit_batch_results(
    cache_manager: CacheManager,
    contexts: list[BatchRequestContext],
    result,
    pad_lengths: list[int] | None = None,
):
    if len(contexts) != len(result.requests):
        raise ValueError("请求上下文与 Batch 结果数量不一致")

    if pad_lengths is None:
        pad_lengths = getattr(
            result,
            "pad_lengths",
            None,
        )

    if pad_lengths is None:
        pad_lengths = [0] * len(contexts)


    if len(pad_lengths) != len(contexts):
        raise ValueError("pad_lengths 必须与请求数量一致")

    for index, (context, request) in enumerate(
            zip(contexts, result.requests)
    ):
        cache_manager.save(
            context.session_id,
            SessionCacheEntry(
                token_ids=tuple(context.input_ids + request.generated_token_ids),
                past_kv=remove_left_padding(
                    request.past_kv,
                    pad_lengths[index],
                ),
                cached_token_count=request.num_computed_tokens,
            ),
        )

def run_staged_batch(
    model,
    reuses: list[CacheReuse],
    max_new_tokens: int,
    eos_id: int | None,
    device: torch.device,
) -> StagedBatchResult:
    if not reuses:
        raise ValueError("reuses 不能为空")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须大于 0")

    request_results = []
    active_original_indices = []
    first_tokens = []

    with torch.no_grad():
        for original_index, reuse in enumerate(reuses):
            input_ids = torch.tensor(
                [reuse.input_ids],
                dtype=torch.long,
                device=device,
            )
            logits, past_kv = model(
                input_ids,
                past_kv=reuse.past_kv,
                use_cache=True,
                position_offset=reuse.position_offset,
            )
            first_token = sample_next(
                logits[:, -1, :],
                temperature=0.0,
            )
            first_token_id = first_token.item()
            computed = (
                reuse.position_offset
                + len(reuse.input_ids)
            )

            request_results.append(BatchRequestResult(
                generated_token_ids=[first_token_id],
                past_kv=past_kv,
                num_computed_tokens=computed,
                finish_reason=(
                    "eos"
                    if first_token_id == eos_id
                    else "length"
                ),
            ))

            if first_token_id != eos_id:
                active_original_indices.append(original_index)
                first_tokens.append(first_token)

    if not active_original_indices or max_new_tokens == 1:
        return StagedBatchResult(
            requests=request_results,
            pad_lengths=[0] * len(reuses),
        )

    entries = []
    for original_index in active_original_indices:
        request = request_results[original_index]
        entries.append(SessionCacheEntry(
            token_ids=(),
            past_kv=request.past_kv,
            cached_token_count=(
                request.num_computed_tokens
            ),
        ))

    initial_past_kv, history_mask = pad_past_kv_left(
        entries,
        device=device,
    )

    initial_computed = {
        original_index: (
            request_results[original_index].num_computed_tokens
        )
        for original_index in active_original_indices
    }
    max_initial_computed = max(initial_computed.values())

    pad_lengths = [0] * len(reuses)
    for original_index in active_original_indices:
        pad_lengths[original_index] = (
            max_initial_computed - initial_computed[original_index]
        )

    remaining = run_variable_batch(
        model,
        torch.cat(first_tokens, dim=0),
        max_new_tokens=max_new_tokens - 1,
        initial_past_kv=initial_past_kv,
        position_offsets=[
            initial_computed[original_index]
            for original_index in active_original_indices
        ],
        history_mask=history_mask,
        eos_id=eos_id,
    )

    for row, original_index in enumerate(active_original_indices):
        request = request_results[original_index]
        remaining_request = remaining.requests[row]

        request.generated_token_ids.extend(
            remaining_request.generated_token_ids
        )
        request.past_kv = remaining_request.past_kv
        request.num_computed_tokens = (
            remaining_request.num_computed_tokens
        )
        request.finish_reason = (
            remaining_request.finish_reason
        )

    return StagedBatchResult(
        requests=request_results,
        pad_lengths=pad_lengths,
    )

