import torch

from squid_serving.batch_runtime import stack_past_kv
from squid_serving.cache import SessionCacheEntry

def _left_pad_value(value, target_length: int):
    if isinstance(value, torch.Tensor):
        if value.shape[0] != 1:
            raise ValueError("每份输入 KV 必须为 B=1")

        current_length = value.shape[2]

        if current_length > target_length:
            raise ValueError("当前 KV 长度超过目标长度")

        pad_length = target_length - current_length
        pad_shape = list(value.shape)
        pad_shape[2] = pad_length

        padding = value.new_zeros(pad_shape)

        return torch.cat([padding, value], dim = 2)

    if isinstance(value, tuple):
        return tuple(_left_pad_value(item, target_length) for item in value)

    if isinstance(value, list):
        return [_left_pad_value(item, target_length) for item in value]

    return value

def pad_past_kv_left(entries: list[SessionCacheEntry], device: torch.device):
    if not entries:
        raise ValueError("entries 不能为空")

    if any(entry is None or entry.past_kv is None for entry in entries):
        raise ValueError("变长组批要求所有请求都有 KV")

    lengths = [entry.cached_token_count for entry in entries]

    target_length = max(lengths)
    padded_entries = []
    mask_rows = []

    for entry, length in zip(entries, lengths):
        pad_length = target_length - length
        padded_entries.append(SessionCacheEntry(
            token_ids = entry.token_ids,
            past_kv = _left_pad_value(entry.past_kv, target_length),
            cached_token_count = entry.cached_token_count,
        ))
        mask_rows.append([False] * pad_length + [True] * length)

    attention_mask = torch.tensor(
        mask_rows,
        dtype=torch.bool,
        device=device,
    )

    return stack_past_kv(padded_entries), attention_mask

def remove_left_padding(value, pad_length: int):
    if isinstance(value, torch.Tensor):
        return value[:, :, pad_length:, :]

    if isinstance(value, tuple):
        return tuple(
            remove_left_padding(item, pad_length)
            for item in value
        )

    if isinstance(value, list):
        return [
            remove_left_padding(item, pad_length)
            for item in value
        ]

    return value
