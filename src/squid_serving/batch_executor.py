from dataclasses import dataclass
from typing import Any

import torch
from squid_serving.cache import (
    CacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from squid_serving.batch_runtime import (
    run_static_batch,
    stack_past_kv,
)
from squid_serving.batch_types import BatchRequestContext


@dataclass
class PreparedBatch:
    contexts: list[BatchRequestContext]
    input_ids: torch.Tensor
    initial_past_kv: Any
    position_offset: int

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

    position_offsets = {reuse.position_offset for reuse in reuses}

    if len(position_offsets) != 1:
        raise ValueError("当前仅支持相同 position_offset 的 Batch")

    has_cache = [
        entry is not None and entry.past_kv is not None
        for entry in entries
    ]

    if any(has_cache) and not all(has_cache):
        raise ValueError("当前不支持缓存与非缓存请求混合组批")

    initial_past_kv = (
        stack_past_kv(entries) if all(has_cache) else None
    )

    input_ids = torch.tensor(
        [reuse.input_ids for reuse in reuses],
        dtype=torch.long,
        device=device,
    )

    return PreparedBatch(
        contexts=contexts,
        input_ids=input_ids,
        initial_past_kv=initial_past_kv,
        position_offset=position_offsets.pop(),
    )


def execute_batch(
        model,
        prepared: PreparedBatch,
        max_new_tokens: int,
        eos_id: int | None = None,
):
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
):
    if len(contexts) != len(result.requests):
        raise ValueError("请求上下文与 Batch 结果数量不一致")

    for context, request in zip(contexts, result.requests):
        cache_manager.save(
            context.session_id,
            SessionCacheEntry(
                token_ids=tuple(context.input_ids + request.generated_token_ids),
                past_kv=request.past_kv,
                cached_token_count=request.num_computed_tokens,
            ),
        )
