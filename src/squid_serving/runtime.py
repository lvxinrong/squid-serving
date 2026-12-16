from dataclasses import dataclass
from typing import Any
import torch
from squid.generate.engine import sample_next
from collections.abc import Iterator

@dataclass
class GenerationResult:
    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    past_kv:Any
    num_computed_tokens: int
    finish_reason: str


def stream_generation(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None,
    past_kv=None,
    position_offset: int = 0,
) -> Iterator[int]:
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("input_ids 必须是 torch.Tensor")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("v1 只支持 batch=1")
    if input_ids.shape[1] == 0:
        raise ValueError("input_ids 不能为空")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 不能小于 0")
    if position_offset < 0:
        raise ValueError("position_offset 不能小于 0")
    if past_kv is None and position_offset != 0:
        raise ValueError("没有 past_kv 时，position_offset 必须为 0")

    prompt_token_ids = input_ids[0].tolist()
    generated_token_ids = []
    num_computed_tokens = (
        position_offset + input_ids.shape[1]
    )
    finish_reason = "length"

    with torch.no_grad():
        logits, past_kv = model(
            input_ids,
            past_kv=past_kv,
            use_cache=True,
            position_offset=position_offset,
        )
        position_offset += input_ids.shape[1]

        for _ in range(max_new_tokens):
            next_token = sample_next(
                logits[:, -1, :],
                temperature=0.0,
            )
            next_token_id = next_token.item()
            generated_token_ids.append(next_token_id)

            yield next_token_id

            if next_token_id == eos_id:
                finish_reason = "eos"
                break

            if len(generated_token_ids) >= max_new_tokens:
                break

            logits, past_kv = model(
                next_token,
                past_kv=past_kv,
                use_cache=True,
                position_offset=position_offset,
            )
            position_offset += 1
            num_computed_tokens += 1

    return GenerationResult(
        prompt_token_ids=prompt_token_ids,
        generated_token_ids=generated_token_ids,
        past_kv=past_kv,
        num_computed_tokens=num_computed_tokens,
        finish_reason=finish_reason,
    )


def run_generation(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None,
    past_kv=None,
    position_offset: int = 0,
) -> GenerationResult:
    stream = stream_generation(
        model,
        input_ids,
        max_new_tokens,
        eos_id,
        past_kv=past_kv,
        position_offset=position_offset,
    )

    while True:
        try:
            next(stream)
        except StopIteration as stop:
            return stop.value

