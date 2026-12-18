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

# 返回的是 Iterator[int]
# 调用方每次调用 next(stream)，生成器从上次暂停的位置继续执行，直到下一个 yield 或 return
# 最后的return是通过 StopIteration.value的方式获取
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
    # input_ids 的形状是 [B, T]：
    # B：Batch 大小，当前强制为 1, T：本次真正要送入模型计算的 Token 数
    # 进入 stream_generation() 的 input_ids 可能不是完整 Prompt，而是 resolve_cache_reuse() 返回的增量输入。
    # input_ids[0].tolist() 是本次实际需要送入模型计算的 Token IDs；缓存命中时通常是增量，不能复用时是全量。
    prompt_token_ids = input_ids[0].tolist()
    # 已经生成的token_ids
    generated_token_ids = []
    # 已经计算过的token数量
    num_computed_tokens = (
        # 这里inputs_ids的shape是啥样子
        # position_offset 可以认为是上一次已经计算过的token + input_ids.shape[1]
        # 旧 KV 已覆盖的 Token 数 + 本次 Forward 新计算的 Token 数。
        position_offset + input_ids.shape[1]
    )
    # 默认值
    finish_reason = "length"

    # prefill和decode是要放在一轮对话中讨论，而不是整个请求中看待。也就是说每一轮对话，都会有prefill和decode。当然可能会存在只有prefill，不需要decode情况
    # Prefill 和 Decode 是“每一轮生成”内部的概念。每一轮新的生成，都会重新经历自己的 Prefill / Decode 过程。
    with torch.no_grad():
        # 调用模型时：表示本次输入的起始位置
        logits, past_kv = model(
            input_ids,
            past_kv=past_kv,
            use_cache=True,
            position_offset=position_offset,
        )
        # 位置偏移量 = 历史已缓存 Token 数 + 本次 Forward 的增量 Token 数
        # Forward 完成后：更新为下一次输入的起始位置
        position_offset += input_ids.shape[1]
        # 最多生成到 max_new_tokens decode阶段
        for _ in range(max_new_tokens):
            # 采样next_token
            next_token = sample_next(
                logits[:, -1, :],
                temperature=0.0,
            )
            # next_token.shape (B, 1)
            # item的作用是: 把只包含一个元素的张量，提取成普通的 Python 标量。
            next_token_id = next_token.item()
            generated_token_ids.append(next_token_id)
            # 等待迭代器调用next(stream)的时候，返回next_token_id
            yield next_token_id
            # 如果是eos_id 跳出 Decode 循环，并设置finish_reason
            if next_token_id == eos_id:
                finish_reason = "eos"
                break
            # 已生成 Token 数达到 max_new_tokens，正常来说这里也需要设置 finish_reason
            # 最开始的时候 finish_reason 默认值是 length 所以就不需要重复设置了
            if len(generated_token_ids) >= max_new_tokens:
                # 但是我决定加上，语义上更明确
                finish_reason = "length"
                break
            # 继续生成下一个logits
            logits, past_kv = model(
                next_token,
                past_kv=past_kv,
                use_cache=True,
                position_offset=position_offset,
            )
            position_offset += 1
            num_computed_tokens += 1
    # 生成结束后，调用方可以通过 StopIteration.value获取这个返回值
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

