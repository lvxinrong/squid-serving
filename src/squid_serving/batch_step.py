from dataclasses import dataclass
from typing import Any

import torch

from squid.generate.engine import sample_next
from squid_serving.batch_runtime import (
    BatchRequestResult,
    _take_batch_row,
    _take_batch_rows,
)
from squid_serving.batch_types import BatchRequestContext
from squid_serving.batch_padding import (
    pad_past_kv_left,
    remove_left_padding,
)
from squid_serving.cache import SessionCacheEntry
from squid_serving.paged_batch import (
    append_paged_batch_rows,
    gather_paged_batch,
)


@dataclass
class BatchStepState:
    # 保存当前状态跟踪的原始请求上下文，按 original_index 排列。
    contexts: list[BatchRequestContext]
    # 表示当前活跃 Batch 包含哪些原始请求。列表中的值是 original_index，列表顺序才对应当前 Batch 行：
    active_indices: list[int]
    # 下一步 Decode 要输入的 Token，形状为：[B_active, 1]
    next_tokens: torch.Tensor
    # 当前活跃请求的执行态 KV，Batch 行与 active_indices 一一对应，可能包含左 Padding。
    past_kv: Any
    # 每个活跃请求下一个 Token 在各自序列中的绝对位置偏移
    position_offsets: list[int]
    # 标记每行历史 KV 中哪些是真实 Token、哪些是 Padding，True 表示有效历史。
    history_mask: torch.Tensor
    # 按 original_index 保存所有请求的执行结果，包括已结束请求，不只保存当前活跃行。
    results: list[BatchRequestResult]

# 采样并过滤eos的请求
# 根据 logits 采样下一批 Token → 检查每个 Token 是否为 EOS → 保存结果并过滤已结束的活跃行
def _sample_and_filter(
    state: BatchStepState,
    logits: torch.Tensor,
    eos_id: int | None,
) -> BatchStepState:
    # 记录活跃请求数量
    batch_size = len(state.active_indices)
    # 所有请求的next_token采样
    next_tokens = sample_next(
        # logits.shape (B, T, vocab_size) 每个位置对词表中的每个 Token 都给出一个分数。
        # logits 是未归一化的原始分数，不是 Softmax 后的概率。
        # 这里更新一个认知 整数索引 -1和切片 -1
        # logits[:, -1, :] 取最后一个序列位置的 logits，并通过整数索引移除 T 维，形状从 [B, T, vocab_size] 变为 [B, vocab_size]。
        logits[:, -1, :],
        temperature=0.0,
    )
    # next_tokens.shape (B, 1) reshape -1
    # 其实就是排平了 变成了 [int,...]
    token_ids = next_tokens.reshape(-1).tolist()
    # 其实这里就是在遍历list 类似java中的，同时获取了 get(i) 和 i
    # for (int row = 0; row < activeIndices.size(); row++) {
    #     int originalIndex = activeIndices.get(row);
    # }
    for row, original_index in enumerate(state.active_indices):
        token_id = token_ids[row]
        # 根据原始下标 获取state中的请求的BatchRequestResult
        request = state.results[original_index]
        request.generated_token_ids.append(token_id)

        if token_id == eos_id:
            # 处理如果token_id == eos_id的请求，这里需要独立保存
            # eos_id -> past_kv 获取eos请求的kv cache，并保存在当前请求的 BatchRequestResult中
            request.past_kv = _take_batch_row(
                state.past_kv,
                row,
            )
            # 更新eos请求的finish_reason
            request.finish_reason = "eos"
    # 如果有请求eos进入了finish流程，这里就需要对state的active进行过滤
    # 通过token_ids中每个token != eos_id 来过滤
    continuing_rows = [
        row
        for row, token_id in enumerate(token_ids)
        if token_id != eos_id
    ]
    # continuing_rows.size() == 0
    if not continuing_rows:
        # 兜底设置，确保state的active = []
        state.active_indices = []
        # 和上面一样，但是这里要保持shape
        state.next_tokens = next_tokens[:0]
        return state

    # 如果 continuing_rows.size() < batch_size 意味着本次_sample_and_filter 有请求eos要退出
    # 所以要对state中的 下一次运行 必要元素进行重写的整形 (也就是过滤掉eos的请求)
    if len(continuing_rows) < batch_size:
        next_tokens = next_tokens[continuing_rows]
        # 对state.past_kv 保留还需要继续decode的请求的past_kv
        state.past_kv = _take_batch_rows(
            state.past_kv,
            continuing_rows,
        )
        # 对 state.active_indices 进行过滤，保留还需要继续decode的
        state.active_indices = [
            state.active_indices[row]
            for row in continuing_rows
        ]
        # 同上
        state.position_offsets = [
            state.position_offsets[row]
            for row in continuing_rows
        ]
        # 同上
        state.history_mask = state.history_mask[
            continuing_rows
        ]
    # 更新state的next_tokens
    state.next_tokens = next_tokens
    return state

def _first_tensor(value):
    if isinstance(value, torch.Tensor):
        return value

    if isinstance(value, (tuple, list)):
        for item in value:
            return _first_tensor(item)

    raise TypeError("past_kv 中没有张量")

# 查找BatchStepState中 活跃请求的相关信息
# 把 state 中的活跃请求逐个拆出来，去掉已有的 KV 左 Padding，整理成独立的 SessionCacheEntry，同时记录请求的全局原始下标。
def _active_entries(state: BatchStepState):
    entries = []
    active_global_indices = []

    for row, local_index in enumerate(state.active_indices):
        context = state.contexts[local_index]
        request = state.results[local_index]
        past_kv = _take_batch_row(state.past_kv, row)
        # physical_length：当前 KV 张量实际占用的序列长度，包含左 Padding。
        physical_length = _first_tensor(past_kv).shape[2]
        # actual_length：请求真实经过模型计算的 Token 数，不包含 Padding。
        actual_length = request.num_computed_tokens
        # 这行 KV 在进入本次合并前，已经携带了多少个旧左 Padding
        existing_padding = physical_length - actual_length

        if existing_padding < 0:
            raise ValueError("KV 物理长度不能小于真实计算长度")

        past_kv = remove_left_padding(
            past_kv,
            existing_padding,
        )
        entries.append(SessionCacheEntry(
            token_ids=(),
            past_kv=past_kv,
            cached_token_count=actual_length,
        ))
        active_global_indices.append(context.original_index)

    return entries, active_global_indices

# 合并当前运行 Batch 与新加入 Batch 的执行状态
"""
left：已经存在的活跃 BatchStepState。
right：准备并入的新 BatchStepState。
device：合并过程中创建 Padding、Mask 等张量所使用的设备，通常就是 Runner 的 self.device。
返回值：合并后的 BatchStepState，供后续统一 Decode。

left state + right state
        ↓
按照请求身份和 Batch 形状重新整理
        ↓
一个新的、可以统一 Decode 的 BatchStepState

合并后的同一个 Batch 行，在所有字段中都必须对应同一个请求。


"""
def merge_batch_step_states(
    # left：已经在运行的旧 Batch
    left: BatchStepState,
    # right：新请求 Prefill 后产生的 Batch
    right: BatchStepState,
    device: torch.device,
) -> BatchStepState:
    if not left.active_indices or not right.active_indices:
        raise ValueError("当前仅支持合并非空活跃 Batch")
    # 获取left中 活跃请求的相关信息
    left_entries, left_active = _active_entries(left)
    # # 获取right中 活跃请求的相关信息
    right_entries, right_active = _active_entries(right)
    entries = left_entries + right_entries
    # past_kv 和 history_mask的合并处理 针对 Left和Right而言
    initial_past_kv, history_mask = pad_past_kv_left(
        entries,
        device=device,
    )

    context_map = {
        # 字典推导式里的“键值对”写法 key = context.original_index; value = context 这个完整对象
        # 等价于
        # context_map = {}
        # for context in left.contexts + right.contexts:
        #     context_map[context.original_index] = context
        context.original_index: context
        for context in left.contexts + right.contexts
    }
    result_map = {
        state.contexts[index].original_index: state.results[index]
        for state in (left, right)
        for index in range(len(state.contexts))
    }

    global_indices = sorted(context_map)

    local_index_by_global = {
        global_index: local_index
        for local_index, global_index in enumerate(global_indices)
    }
    active_indices = [
        local_index_by_global[global_index]
        for global_index in left_active + right_active
    ]

    position_offsets = [
        entry.cached_token_count
        for entry in entries
    ]

    return BatchStepState(
        contexts=[
            context_map[index]
            for index in global_indices
        ],
        active_indices=active_indices,
        next_tokens=torch.cat([
            left.next_tokens,
            right.next_tokens,
        ], dim=0),
        past_kv=initial_past_kv,
        position_offsets=position_offsets,
        history_mask=history_mask,
        results=[
            result_map[index]
            for index in global_indices
        ],
    )

# 启动新 Batch：执行 Prefill、采样首 Token，并初始化后续 Decode 所需的 BatchStepState
# start_batch_step() 是一个新 Batch 的执行入口.不只是处理 Prefill，而是完成：
# Prefill：把完整的 input_ids 交给模型，得到 logits 和初始 KV Cache。
# 采样首 Token：根据最后一个位置的 logits，为每个请求生成第一个 Token。
# 初始化执行状态：组装 BatchStepState，保存后续 Decode 需要的 next_tokens、past_kv、active_indices、position_offsets、history_mask 和 results 等。
# 处理首 Token 结束：如果某个请求采样到的第一个 Token 就是 EOS，也会通过 _sample_and_filter() 在这里标记结束，并从后续活跃 Batch 中移除。
def start_batch_step(
    model,
    contexts: list[BatchRequestContext],
    input_ids: torch.Tensor,
    eos_id: int | None = None,
) -> BatchStepState:
    if input_ids.ndim != 2:
        raise ValueError("input_ids 必须是 [B, T]")
    if input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
        raise ValueError("Batch 和 Token 序列不能为空")

    batch_size, input_length = input_ids.shape

    if len(contexts) != batch_size:
        raise ValueError("contexts 必须与 Batch 行数一致")
    # prefill阶段
    with torch.no_grad():
        logits, past_kv = model(
            input_ids,
            past_kv=None,
            use_cache=True,
            position_offsets=[0] * batch_size,
        )
    # 创建BatchStepState
    state = BatchStepState(
        contexts=contexts,
        active_indices=list(range(batch_size)),
        # next_tokens 的初始占位值，形状为 (B, 1)
        # Prefill 后会被真实采样得到的 next_tokens 覆盖
        next_tokens=input_ids[:, :1],
        past_kv=past_kv,
        # 初始的时候，所有批次的position_offsets 处于同一发车线
        # 当前这个新 Batch 内的请求，每个请求下一次输入模型时，Token 应使用的位置偏移
        # # 当前新 Batch 的 Prompt 等长，Prefill 后下一次 Decode 都从 input_length 位置开始
        position_offsets=[input_length] * batch_size,
        # 初始 Prompt 等长且无 Padding，所有位置都是有效 Token
        # history_mask.shape = (B, T)，True 表示有效，False 表示 Padding
        history_mask=torch.ones(
            # 每个请求的每个 Prompt 位置都有一个标记
            (batch_size, input_length),
            # ones 因此是 True，而不是浮点数 1.0
            dtype=torch.bool,
            # 与输入处于同一 CPU/GPU 设备
            device=input_ids.device,
        ),
        # 为每个请求创建独立的结果对象，下标与请求的 original_index 对应
        # Prompt 计算量先记为 input_length；生成 Token 和单请求 KV 后续逐步写入
        # finish_reason 默认按长度结束，若采到 EOS 再改为 "eos"
        results=[
            BatchRequestResult(
                # generated_token_ids=[]：还没有记录生成 Token。接下来 _sample_and_filter() 会把首 Token 追加进来。
                generated_token_ids=[],
                # past_kv=None：这里存的是单个请求最终拆出来的 KV。运行期间，KV 以批次形式统一保存在 state.past_kv；请求结束时才通过 _take_batch_row() 拆出来写到这里。
                past_kv=None,
                # 记录 Prompt 部分经过模型计算的 Token 数。首 Token 虽然即将被采样出来，但尚未作为输入送入模型，所以这里不额外加一。
                num_computed_tokens=input_length,
                # 默认结束原因，不表示请求现在已经结束。如果之后采到 EOS，会被改为 "eos"；如果因为达到生成长度而结束，就保持 "length"。
                finish_reason="length",
            )
            for _ in range(batch_size)
        ],
    )
    # 根据 Prefill logits 采样并记录首 Token，更新 state.next_tokens
    # 若首 Token 即 EOS，保存该请求的 KV，并过滤后续活跃 Batch 的状态
    return _sample_and_filter(
        state,
        logits,
        eos_id,
    )

# 逐步decode
def decode_one_step(
    model,
    state: BatchStepState,
    eos_id: int | None = None,
    paged_kv_store=None,
) -> BatchStepState:
    if not state.active_indices:
        raise ValueError("当前没有活跃请求")

    batch_size = len(state.active_indices)

    # decode阶段，next_tokens,也就是意味着model的input_ids，所以形状必须是 (B, 1)
    if state.next_tokens.shape != (batch_size, 1):
        raise ValueError("Decode 输入必须是 [B_active, 1]")
    # 兜底校验 检查批次数量和每个活跃请求下一个 Token 在各自序列中的绝对位置偏移 数量要一致
    if len(state.position_offsets) != batch_size:
        raise ValueError("position_offsets 与活跃 Batch 不一致")
    # 同上
    if state.history_mask.shape[0] != batch_size:
        raise ValueError("history_mask 与活跃 Batch 不一致")

    sequence_ids = None

    if paged_kv_store is not None:
        sequence_ids = [
            state.contexts[index].request_id
            for index in state.active_indices
        ]
        expected_lengths = [
            paged_kv_store.valid_token_count(sequence_id)
            for sequence_id in sequence_ids
        ]

        if state.position_offsets != expected_lengths:
            raise ValueError(
                "Decode 位置与 Paged KV 长度不一致"
            )

        state.past_kv, state.history_mask = (
            gather_paged_batch(
                paged_kv_store,
                sequence_ids,
                device=state.next_tokens.device,
            )
        )


    # decode 先用旧状态把当前 Token 送入模型，再提交这个 Token 带来的状态变化。
    with torch.no_grad():
        logits, past_kv = model(
            state.next_tokens,
            past_kv = state.past_kv,
            use_cache = True,
            position_offsets = state.position_offsets,
            history_mask = state.history_mask,
        )
    # 更新state的past_kv
    if paged_kv_store is not None:
        actual_lengths = [
            offset + 1
            for offset in state.position_offsets
        ]
        append_paged_batch_rows(
            paged_kv_store,
            sequence_ids,
            past_kv,
            actual_lengths,
        )

    state.past_kv = past_kv
    # 更新state的各自序列中的绝对位置偏移
    state.position_offsets = [
        offset + 1
        for offset in state.position_offsets
    ]
    # 更新padding掩码, 其实就是在history_mask的T维度 append一个true
    state.history_mask = torch.cat([
        state.history_mask,
        torch.ones(
            (batch_size, 1),
            dtype = torch.bool,
            device = state.next_tokens.device,
        ),
        # 按照T维度拼接
    ], dim = 1)
    # 本轮每个活跃请求都有一个 Token 被实际送入模型
    # 按原始下标累加计算量；新采样的 Token 等下次 Decode 时再计数
    for original_index in state.active_indices:
        state.results[
            original_index
        ].num_computed_tokens += 1
    # 采样下一个 Token，并处理首发 EOS、结果记录与活跃 Batch 过滤
    return _sample_and_filter(
        state,
        logits,
        eos_id,
    )


def finalize_batch_step(
    state: BatchStepState,
) -> BatchStepState:
    for row, original_index in enumerate(state.active_indices):
        request = state.results[original_index]
        request.past_kv = _take_batch_row(
            state.past_kv,
            row,
        )

    return state


def start_chunked_batch_step(
    model,
    context: BatchRequestContext,
    input_ids: torch.Tensor,
    chunk_size: int,
    eos_id: int | None = None,
) -> BatchStepState:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Chunked Prefill 当前仅支持 [1, T]")
    if input_ids.shape[1] < 1:
        raise ValueError("输入 Token 不能为空")
    if chunk_size < 1:
        raise ValueError("chunk_size 必须大于 0")

    input_length = input_ids.shape[1]
    past_kv = None
    logits = None

    for start in range(0, input_length, chunk_size):
        end = min(start + chunk_size, input_length)
        chunk = input_ids[:, start:end]

        with torch.no_grad():
            logits, past_kv = model(
                chunk,
                past_kv=past_kv,
                use_cache=True,
                position_offsets=[start],
            )

    return complete_chunked_batch_step(
        context,
        input_ids,
        past_kv,
        logits,
        eos_id,
    )

def complete_chunked_batch_step(
        context: BatchRequestContext,
        input_ids: torch.Tensor,
        past_kv,
        logits: torch.Tensor,
        eos_id: int | None = None,
) -> BatchStepState:

    input_length = input_ids.shape[1]

    state = BatchStepState(
        contexts=[context],
        active_indices=[0],
        next_tokens=input_ids[:, :1],
        past_kv=past_kv,
        position_offsets=[input_length],
        history_mask=torch.ones(
            (1, input_length),
            dtype=torch.bool,
            device=input_ids.device,
        ),
        results=[
            BatchRequestResult(
                generated_token_ids=[],
                past_kv=None,
                num_computed_tokens=input_length,
                finish_reason="length",
            )
        ],
    )

    return _sample_and_filter(
        state,
        logits,
        eos_id,
    )
