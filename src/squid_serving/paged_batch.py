import torch

from squid_serving.batch_padding import (
    pad_past_kv_left,
    remove_left_padding,
)
from squid_serving.batch_runtime import (
    _take_batch_row,
)
from squid_serving.cache import SessionCacheEntry
from squid_serving.paged_kv import PagedKVStore


def gather_paged_batch(
    store: PagedKVStore,
    sequence_ids: list[str],
    device: torch.device,
):
    if not sequence_ids:
        raise ValueError("sequence_ids 不能为空")

    entries = []

    for sequence_id in sequence_ids:
        length = store.valid_token_count(sequence_id)
        entries.append(SessionCacheEntry(
            token_ids=(),
            past_kv=store.read_sequence(sequence_id),
            cached_token_count=length,
        ))

    return pad_past_kv_left(
        entries,
        device=device,
    )


def append_paged_batch_rows(
    store: PagedKVStore,
    sequence_ids: list[str],
    past_kv,
    actual_lengths: list[int],
):
    if not sequence_ids:
        raise ValueError("sequence_ids 不能为空")
    if len(sequence_ids) != len(actual_lengths):
        raise ValueError("actual_lengths 必须与 Batch 行一致")
    if len(set(sequence_ids)) != len(sequence_ids):
        raise ValueError("sequence_id 不能重复")
    if not past_kv:
        raise ValueError("past_kv 不能为空")

    batch_size = past_kv[0][0].shape[0]
    if batch_size != len(sequence_ids):
        raise ValueError("past_kv Batch 与 sequence_ids 不一致")

    prepared = []

    for row, (
        sequence_id,
        actual_length,
    ) in enumerate(zip(
        sequence_ids,
        actual_lengths,
    )):
        if type(actual_length) is not int:
            raise ValueError("actual_length 必须是整数")

        row_past = _take_batch_row(past_kv, row)
        physical_length = row_past[0][0].shape[2]
        pad_length = physical_length - actual_length

        if pad_length < 0:
            raise ValueError(
                "KV 物理长度不能小于真实 Token 数"
            )

        old_length = store.valid_token_count(sequence_id)
        if actual_length <= old_length:
            raise ValueError("Batch KV 没有新增 Token")

        row_past = remove_left_padding(
            row_past,
            pad_length,
        )
        prepared.append((sequence_id, row_past))

    store.append_full_batch(prepared)
