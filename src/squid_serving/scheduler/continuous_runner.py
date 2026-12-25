from dataclasses import dataclass

import torch

from squid_serving.batch_runtime import (
    BatchRequestResult,
    _take_batch_row,
    _take_batch_rows,
)
from squid_serving.batch_step import (
    BatchStepState,
    decode_one_step,
    merge_batch_step_states,
    start_batch_step,
    finalize_batch_step,
    complete_chunked_batch_step,
)
from squid_serving.batch_types import BatchRequestContext
from squid_serving.scheduler.continuous import (
    ContinuousRequestSpec,
    ContinuousScheduleEvent,
)
from typing import Any
from squid_serving.paged_kv import PagedKVStore
from squid_serving.batch_padding import (
    remove_left_padding,
)


# 调度信息和执行信息组合成 Runner 的一个输入
# 一个对象负责调度时间与长度，另一个对象负责真实执行身份与输入；Runner 需要两者才能工作。
@dataclass(frozen=True)
class ContinuousExecutionRequest:
    # 请求什么时候到达？
    # 需要生成多少个 Token？
    spec: ContinuousRequestSpec
    # 这是哪个 request_id / session_id？
    # 原始 Batch 下标是什么？
    # 本次输入 Token IDs 是什么？
    context: BatchRequestContext

@dataclass
class ContinuousPrefillProgress:
    request: ContinuousExecutionRequest
    input_ids: torch.Tensor
    next_index: int
    past_kv: Any


@dataclass(frozen=True)
class ContinuousTokenEvent:
    step: int
    request_id: str
    token_id: int
    # phase 区分 "prefill" 和 "decode"，后续测 TTFT 和 Decode 时也会用到。
    phase: str

# 输出
@dataclass
class ContinuousRunResult:
    # 调度器执行的事件集合, 执行过程发生了什么
    # 用于观察 请求何时加入, 每一步 Batch 由哪些请求组成, 请求何时退出
    events: tuple[ContinuousScheduleEvent, ...]
    # 调度器的执行结果 每个请求真正生成了什么
    # 每个BatchRequestResult包含:
    # generated_token_ids：实际生成的 Token IDs
    # past_kv：该请求最终的 KV
    # num_computed_tokens：真实 KV 覆盖的 Token 数
    # finish_reason：结束原因
    results: list[BatchRequestResult]

# 把已经结束的请求从当前活跃 Batch 中移除，同时保存它们结束时的 KV 结果。
def _remove_finished(
    # 当前 Batch 的执行状态，包括：活跃请求下标，下一步输入 Token， 当前 KV， 每行位置， 历史 Mask，
    state: BatchStepState,
    # 已经结束的请求的原始下标集合。
    finished_original_indices: set[int],
):

    finished_local_indices = {
        local_index
        for local_index, context in enumerate(state.contexts)
        if context.original_index in finished_original_indices
    }

    continuing_rows = []
    for row, local_index in enumerate(state.active_indices):
        if local_index in finished_local_indices:
            request = state.results[local_index]
            request.past_kv = _take_batch_row(
                state.past_kv,
                row,
            )
        else:
            continuing_rows.append(row)


    # 如果没有需要继续执行的活跃请求
    if not continuing_rows:
        # 设置state的活跃请求队列 为空
        state.active_indices = []
        # 保留张量类型和形状规则，但把 Batch 行数切成 0
        # 当前没有活跃请求，也没有下一步可输入的 Token，但状态结构仍然完整。
        state.next_tokens = state.next_tokens[:0]
        return state

    # 判断是否有请求退出，因此需要过滤
    # 行号可以变化，原始结果位置不变；所有执行张量按同一组行同步收缩，返回后可以直接进入下一次 Decode。
    if len(continuing_rows) < len(state.active_indices):
        # 保留所有需要继续生成的请求的next_tokens
        # state.next_tokens[continuing_rows] 切片 按照 continuing_rows 下标集合保存
        state.next_tokens = state.next_tokens[continuing_rows]
        # 保留所有需要继续生成请求的past_kv
        state.past_kv = _take_batch_rows(
            state.past_kv,
            continuing_rows,
        )
        # 更新 state.active_indices 只保留需要继续执行的请求
        state.active_indices = [
            state.active_indices[row]
            for row in continuing_rows
        ]
        # 同理
        state.position_offsets = [
            state.position_offsets[row]
            for row in continuing_rows
        ]
        # 同理
        state.history_mask = state.history_mask[
            continuing_rows
        ]
    # 返回当前的state
    return state

# 一个 ContinuousBatchRunner 对应一组预先定义好的 requests，不是一个请求创建一个 Runner。
class ContinuousBatchRunner:
    def __init__(
        self,
        model, # model：整组请求共享的模型；
        requests: list[ContinuousExecutionRequest], # requests：本次实验要处理的所有请求；
        device: torch.device, # device：执行设备；
        max_batch_size: int = 3, # max_batch_size：同时最多处理多少请求。
        max_tokens_per_step: int | None = None,
        paged_kv_store: PagedKVStore | None = None,
    ):

        if max_batch_size < 1:
            raise ValueError("max_batch_size 必须大于 0")

        if (
            max_tokens_per_step is not None
            and max_tokens_per_step < 1
        ):
            raise ValueError("max_tokens_per_step 必须大于 0")

        self.max_tokens_per_step = max_tokens_per_step


        self.model = model
        # 按照请求的arrival_step 进行排序
        self.requests = sorted(
            requests,
            key=lambda request: request.spec.arrival_step,
        )
        self.device = device
        self.max_batch_size = max_batch_size
        # 按照 original_index 进行排序
        original_indices = sorted(
            request.context.original_index
            for request in self.requests
        )
        # 所有请求的 original_index 是否恰好组成一组从 0 开始、连续且不重复的下标。
        if original_indices != list(range(len(requests))):
            raise ValueError("original_index 必须连续")

        self._next_original_index = (
            max(original_indices) + 1
            if original_indices
            else 0
        )

        for request in self.requests:
            if request.spec.request_id != request.context.request_id:
                raise ValueError("spec 与 context 的 request_id 必须一致")

        # 尚未到达的预设请求
        self.pending = list(self.requests)
        # 已经到达、等待准入的请求
        self.waiting = []
        # 当前真实 Batch 执行状态
        self.state = None
        # 从 Runner 启动至今的事件
        self.events = []
        self.token_events = []
        # 已结束请求 ID
        self.finished = set()
        # 所有已启动请求的结果
        self.all_results = {}
        # 当前调度步
        self.step = 0
        self.chunked_prefill = None

        self.paged_kv_store = paged_kv_store


    # 把当前 state 中每个请求的结果对象，按 request_id 登记到 self.all_results。这里保存的是结果对象引用，后续结果对象更新时，字典里的同一个对象也会体现变化。
    def _capture_state(self, current_state: BatchStepState):
        for index, context in enumerate(current_state.contexts):
            self.all_results[context.request_id] = (
                current_state.results[index]
            )


    def _new_chunked_prefill(self, request):
        progress = ContinuousPrefillProgress(
            request=request,
            input_ids=torch.tensor(
                [request.context.input_ids],
                dtype=torch.long,
                device=self.device,
            ),
            next_index=0,
            past_kv=None,
        )

        if self.paged_kv_store is not None:
            self.paged_kv_store.create_sequence(
                request.spec.request_id
            )

        return progress

    def _advance_chunked_prefill(
        self,
        progress,
        chunk,
    ):
        start = progress.next_index

        if self.paged_kv_store is None:
            with torch.no_grad():
                logits, past_kv = self.model(
                    chunk,
                    past_kv=progress.past_kv,
                    use_cache=True,
                    position_offsets=[start],
                )
            progress.past_kv = past_kv
            return logits

        sequence_id = progress.request.spec.request_id
        old_length = self.paged_kv_store.valid_token_count(
            sequence_id
        )
        if old_length != start:
            raise RuntimeError(
                "Paged KV 长度与 Prefill 进度不一致"
            )

        old_past = (
            self.paged_kv_store.read_sequence(sequence_id)
            if old_length > 0
            else None
        )

        with torch.no_grad():
            logits, past_kv = self.model(
                chunk,
                past_kv=old_past,
                use_cache=True,
                position_offsets=[start],
            )

        returned_length = past_kv[0][0].shape[2]
        expected_length = start + chunk.shape[1]
        if returned_length != expected_length:
            raise RuntimeError(
                "模型返回 KV 长度与 Chunk 进度不一致"
            )

        if old_length == 0:
            self.paged_kv_store.write_sequence(
                sequence_id,
                past_kv,
            )
        else:
            self.paged_kv_store.append_full_sequence(
                sequence_id,
                past_kv,
            )

        return logits

    def _chunked_prefill_past(self, progress):
        if self.paged_kv_store is None:
            return progress.past_kv

        if progress.next_index == 0:
            return None

        return self.paged_kv_store.read_sequence(
            progress.request.spec.request_id
        )

    def _release_chunked_prefill(self, progress):
        if self.paged_kv_store is not None:
            self.paged_kv_store.release_sequence(
                progress.request.spec.request_id
            )

    def _store_prefill_state(self, state):
        if self.paged_kv_store is None:
            return

        prepared = []

        for index, context in enumerate(state.contexts):
            result = state.results[index]

            if result.past_kv is not None:
                past_kv = result.past_kv
            else:
                row = state.active_indices.index(index)
                past_kv = _take_batch_row(
                    state.past_kv,
                    row,
                )

            physical_length = (
                past_kv[0][0].shape[2]
            )
            pad_length = (
                physical_length
                - result.num_computed_tokens
            )
            if pad_length < 0:
                raise ValueError(
                    "Prefill KV 物理长度小于真实长度"
                )

            past_kv = remove_left_padding(
                past_kv,
                pad_length,
            )
            prepared.append((
                context.request_id,
                past_kv,
            ))

        self.paged_kv_store.write_batch(prepared)


    def _release_paged_sequence(self, request_id: str):
        if self.paged_kv_store is not None:
            self.paged_kv_store.release_sequence(
                request_id
            )



    # 只要还有未到请求、等待准入请求或活跃 Batch，就返回 True。state 存在但 active_indices=[] 时，不表示还有活跃工作。
    def _has_work(self) -> bool:
        return bool(
            self.pending
            or self.waiting
            or (
                self.state is not None
                and self.state.active_indices
            )
        )

    def submit(
        self,
        request_id: str,
        session_id: str,
        input_ids: list[int],
        num_tokens: int,
    ):
        if not input_ids:
            raise ValueError("input_ids 不能为空")
        if num_tokens < 1:
            raise ValueError("num_tokens 必须大于 0")
        if any(
            request.spec.request_id == request_id
            for request in self.requests
        ):
            raise ValueError("request_id 不能重复")

        request = ContinuousExecutionRequest(
            spec=ContinuousRequestSpec(
                request_id=request_id,
                arrival_step=self.step,
                num_tokens=num_tokens,
            ),
            context=BatchRequestContext(
                request_id=request_id,
                session_id=session_id,
                original_index=self._next_original_index,
                input_ids=list(input_ids),
            ),
        )

        self.requests.append(request)
        self.waiting.append(request)
        self._next_original_index += 1


    def cancel(
        self,
        request_id: str,
        finish_reason: str = "cancelled",
    ) -> bool:
        if finish_reason not in {"cancelled", "timeout"}:
            raise ValueError("不支持的取消原因")

        request = next(
            (request for request in self.requests
             if request.spec.request_id == request_id
             ),
            None,
        )

        if request is None or request_id in self.finished:
            return False

        progress = self.chunked_prefill
        if (
            progress is not None
            and progress.request.spec.request_id == request_id
        ):
            past_kv = self._chunked_prefill_past(progress)
            self._release_chunked_prefill(progress)

            self.all_results[request_id] = BatchRequestResult(
                generated_token_ids=[],
                past_kv=past_kv,
                num_computed_tokens=progress.next_index,
                finish_reason=finish_reason,
            )
            self.chunked_prefill = None

        result = self.all_results.get(request_id)
        if result is None:
            result = BatchRequestResult(
                generated_token_ids=[],
                past_kv=None,
                num_computed_tokens=0,
                finish_reason=finish_reason,
            )
            self.all_results[request_id] = result
        else:
            result.finish_reason = finish_reason

        is_active = (
            self.state is not None
            and any(
                self.state.contexts[index].request_id == request_id
                for index in self.state.active_indices
            )
        )

        if is_active:
            _remove_finished(
                self.state,
                {request.context.original_index},
            )
            self._release_paged_sequence(request_id)

            if not self.state.active_indices:
                self.state = None

        else:
            self.pending = [
                pending for pending in self.pending
                if pending.spec.request_id != request_id
            ]
            self.waiting = [
                waiting
                for waiting in self.waiting
                if waiting.spec.request_id != request_id
            ]

        self.finished.add(request_id)
        self.events.append(ContinuousScheduleEvent(
            step=self.step,
            action="finish",
            request_ids=(request_id,),
        ))
        return True

    # 执行张量本来就已经只保留活跃行
    # → contexts/results 也只保留活跃请求
    # → active_indices 重新映射为 0..N-1
    # → 完成请求的结果对象只由外部消费者持有
    def _compact_state_to_active(self):
        if self.state is None:
            return

        active_local_indices = self.state.active_indices
        self.state.contexts = [
            self.state.contexts[index]
            for index in active_local_indices
        ]
        self.state.results = [
            self.state.results[index]
            for index in active_local_indices
        ]
        self.state.active_indices = list(
            range(len(active_local_indices))
        )

    def drain_finished(
        self,
    ) -> list[tuple[BatchRequestContext, BatchRequestResult]]:
        completed = []
        remaining_requests = []

        for request in self.requests:
            request_id = request.spec.request_id
            if request_id in self.finished:
                completed.append((
                    request.context,
                    self.all_results.pop(request_id),
                ))
                self.finished.remove(request_id)
            else:
                remaining_requests.append(request)

        self.requests = remaining_requests

        if completed:
            self._compact_state_to_active()

        return completed

    def drain_events(self) -> tuple[ContinuousScheduleEvent, ...]:
        events = tuple(self.events)
        self.events = []
        return events

    def drain_token_events(self) -> tuple[ContinuousTokenEvent, ...]:
        events = tuple(self.token_events)
        self.token_events = []
        return events




    def run(self, eos_id: int | None = None) -> ContinuousRunResult:
        while self._has_work():
            self.run_step(eos_id=eos_id)

        results = [
            self.all_results[request.spec.request_id]
            for request in sorted(
                self.requests,
                key=lambda request: (
                    request.context.original_index
                ),
            )
        ]
        return ContinuousRunResult(
            events=tuple(self.events),
            results=results,
        )


    def run_step(
            self,
            eos_id: int | None = None,
    ) -> tuple[ContinuousScheduleEvent, ...]:

        pending = self.pending
        waiting = self.waiting
        state = self.state
        finished = self.finished
        all_results = self.all_results
        step = self.step

        # 只收集本调度步的事件
        events = []

        token_events = []

        # len(pending) > 0 or len(waiting) > 0 or (state != null and len(state.active_indices) > 0)
        # 只要还有未到请求、等待请求，或者当前仍有活跃 Batch，就继续调度。
        if pending or waiting or (
                state is not None and state.active_indices
        ):
            step_tokens_used = 0
            # pending 有值 且 pending中 arrival_step 最小的请求 <= 当前调度器的全局step
            # 加入到waiting队列, arrival_step > step 的请求依然保留在pending中，等待下一次循环开始
            # 把所有已经到达当前 step 的请求，从 pending 移到 waiting。
            while pending and pending[0].spec.arrival_step <= step:
                waiting.append(pending.pop(0))
            # state != null && state.active_indices.size() > 0
            # 本轮开始时是否已有 Batch 运行, active_indices 非空，表示当前有活跃请求，也就是当前有 Batch 正在运行。
            # Runner 约定 只要 active_indices 非空，就表示这些请求已经准入，正在当前 Batch 中执行。
            had_active = (
                state is not None and bool(state.active_indices)
            )
            # len(waiting) > 0 && had_active == false
            # 等待队列中有请求排队，并且state.active_indices.size() == 0
            # 等待队列中有请求，但本轮开始时没有活跃 Batch，因此需要启动一个新 Batch。
            if (
                    waiting
                    and not had_active
                    and (
                    self.chunked_prefill is not None
                    or (
                            self.max_tokens_per_step is not None
                            and len(waiting[0].context.input_ids)
                            > self.max_tokens_per_step
                    )
            )
            ):
                progress = self.chunked_prefill

                if progress is None:
                    request = waiting[0]
                    progress = self._new_chunked_prefill(request)
                    self.chunked_prefill = progress

                input_length = progress.input_ids.shape[1]
                start = progress.next_index
                end = min(
                    start + self.max_tokens_per_step,
                    input_length,
                )
                chunk = progress.input_ids[:, start:end]

                logits = self._advance_chunked_prefill(
                    progress,
                    chunk,
                )
                progress.next_index = end
                chunk_tokens = end - start
                step_tokens_used += chunk_tokens

                events.append(ContinuousScheduleEvent(
                    step=step,
                    action="prefill",
                    request_ids=(
                        progress.request.spec.request_id,
                    ),
                    input_tokens=chunk_tokens,
                ))

                if end == input_length:
                    waiting.pop(0)
                    past_kv = self._chunked_prefill_past(progress)
                    state = complete_chunked_batch_step(
                        progress.request.context,
                        progress.input_ids,
                        past_kv,
                        logits,
                        eos_id=eos_id,
                    )
                    self.chunked_prefill = None
                    self._capture_state(state)

                    result = all_results[
                        progress.request.spec.request_id
                    ]
                    token_events.append(ContinuousTokenEvent(
                        step=step,
                        request_id=(
                            progress.request.spec.request_id
                        ),
                        token_id=result.generated_token_ids[-1],
                        phase="prefill",
                    ))

            elif waiting and not had_active:
                # # waiting中取最多 max_batch_size 个请求 组成一个新的批次请求 admitted
                # admitted = waiting[:self.max_batch_size]
                # # 清理waiting中已经进入到admitted的请求
                # del waiting[:len(admitted)]

                admitted = []
                prefill_tokens = 0

                for request in waiting[:self.max_batch_size]:
                    request_tokens = len(
                        request.context.input_ids
                    )
                    if (
                        self.max_tokens_per_step is not None
                        and prefill_tokens + request_tokens
                        > self.max_tokens_per_step
                    ):
                        if not admitted:
                            raise ValueError(
                                "单个请求 Prefill 超过每步 Token 预算，"
                                "等待 Chunked Prefill"
                            )
                        break

                    admitted.append(request)
                    prefill_tokens += request_tokens

                del waiting[:len(admitted)]


                # 记录新的admitted批次中每个请求的 input_ids的长度
                input_lengths = set(
                    len(request.context.input_ids)
                    for request in admitted
                )
                # 判断新进的请求的input_ids.length 是否都一致，不一致无法组成一个批次
                # (B, T)  本批请求是否只有一种输入长度。
                if len(input_lengths) != 1:
                    raise ValueError("初始 Batch 的输入长度必须一致")

                # 新批次的所有请求的上下文集合
                # 按准入顺序取出所有请求上下文，保持 Batch 行与请求的顺序一致。
                contexts = [
                    request.context
                    for request in admitted
                ]
                # 新批次的所有请求的input_ids集合
                input_ids = torch.tensor(
                    [context.input_ids for context in contexts],
                    dtype=torch.long,
                    device=self.device,
                )
                # 开始当前新的批次请求, 执行 Prefill 和首 Token 采样
                # 调度层保留 admitted，执行层只接收它真正需要的 contexts 和 input_ids
                # start_batch_step：Prefill + 首 Token，返回执行状态
                state = start_batch_step(
                    self.model,
                    contexts,
                    input_ids,
                    eos_id=eos_id,
                )
                self._store_prefill_state(state)
                step_tokens_used += prefill_tokens
                # 把当前 BatchStepState 中每个请求的执行结果，按 request_id 登记到 all_results 中。
                self._capture_state(state)

                for request in admitted:
                    result = all_results[request.spec.request_id]
                    token_events.append(ContinuousTokenEvent(
                        step=step,
                        request_id=request.spec.request_id,
                        token_id=result.generated_token_ids[-1],
                        phase="prefill",
                    ))

                # 记录这次 Prefill 的调度轨迹
                # 事件记录放在执行之后，表示“这次 Prefill 已经发生”，不是仅记录计划。
                events.append(ContinuousScheduleEvent(
                    step=step,
                    action="prefill",
                    request_ids=tuple(
                        request.spec.request_id
                        for request in admitted
                    ),
                    input_tokens=prefill_tokens,
                ))
            # 当前已经有活跃请求 前面判断“是否从空闲状态启动新 Batch”；这里判断“是否已有 Batch 需要继续运行”。
            elif had_active:
                # 活跃请求继续 Decode 的同时，长 Prompt 使用剩余 Token 预算逐块 Prefill
                active_count = len(state.active_indices)
                should_chunk = bool(
                    waiting
                    and active_count < self.max_batch_size
                    and self.max_tokens_per_step is not None
                    and (
                        self.chunked_prefill is not None
                        or len(waiting[0].context.input_ids)
                        + active_count
                        + 1
                        > self.max_tokens_per_step
                    )
                )

                if should_chunk:
                    # 为旧 Batch Decode 和可能的新请求 Decode 预留位置。
                    decode_reserve = active_count + 1
                    available_tokens = (
                        self.max_tokens_per_step
                        - decode_reserve
                    )

                    if available_tokens > 0:
                        progress = self.chunked_prefill

                        if progress is None:
                            request = waiting[0]
                            progress = self._new_chunked_prefill(request)
                            self.chunked_prefill = progress

                        input_length = (
                            progress.input_ids.shape[1]
                        )
                        start = progress.next_index
                        end = min(
                            start + available_tokens,
                            input_length,
                        )
                        chunk = progress.input_ids[
                            :, start:end
                        ]

                        logits = self._advance_chunked_prefill(
                            progress,
                            chunk,
                        )
                        progress.next_index = end
                        chunk_tokens = end - start
                        step_tokens_used += chunk_tokens

                        events.append(ContinuousScheduleEvent(
                            step=step,
                            action="prefill",
                            request_ids=(
                                progress.request.spec.request_id,
                            ),
                            input_tokens=chunk_tokens,
                        ))

                        if end == input_length:
                            waiting.pop(0)
                            past_kv = self._chunked_prefill_past(progress)
                            new_state = complete_chunked_batch_step(
                                progress.request.context,
                                progress.input_ids,
                                past_kv,
                                logits,
                                eos_id=eos_id,
                            )
                            self._capture_state(new_state)

                            request_id = (
                                progress.request.spec.request_id
                            )
                            result = all_results[request_id]
                            completed_on_prefill = (
                                result.finish_reason == "eos"
                                or len(
                                    result.generated_token_ids
                                )
                                >= progress.request.spec.num_tokens
                            )

                            if completed_on_prefill:
                                finalize_batch_step(new_state)
                            else:
                                state = merge_batch_step_states(
                                    state,
                                    new_state,
                                    device=self.device,
                                )
                                self._capture_state(state)

                            token_events.append(
                                ContinuousTokenEvent(
                                    step=step,
                                    request_id=request_id,
                                    token_id=(
                                        result.generated_token_ids[-1]
                                    ),
                                    phase="prefill",
                                )
                            )
                            self.chunked_prefill = None
                # waiting.size() > 0 && active_indices.size() < max_batch_size
                # waiting 队列有值，且当前活跃请求数量 小于 最大请求并发处理数量
                while (
                        waiting
                        and not should_chunk
                        and len(state.active_indices)
                        < self.max_batch_size
                ):
                    arrived = waiting[0]
                    prefill_tokens = len(
                        arrived.context.input_ids
                    )
                    decode_tokens = (
                        len(state.active_indices) + 1
                    )

                    if (
                        self.max_tokens_per_step is not None
                        and step_tokens_used
                        + prefill_tokens
                        + decode_tokens
                        > self.max_tokens_per_step
                    ):
                        break

                    waiting.pop(0)

                    # # 新进入批次的请求需要先执行 prefill，也就是调用start_batch_step()
                    # new_state = start_batch_step(
                    #     self.model,
                    #     [arrived.context],
                    #     torch.tensor(
                    #         [arrived.context.input_ids],
                    #         dtype=torch.long,
                    #         device=self.device,
                    #     ),
                    #     eos_id=eos_id,
                    # )
                    # # 把新请求合并进活跃 Batch
                    # state = merge_batch_step_states(
                    #     state,
                    #     new_state,
                    #     device=self.device,
                    # )
                    # # 把当前 BatchStepState 中每个请求的执行结果，按 request_id 登记到 all_results 中。
                    # self._capture_state(state)
                    #
                    # result = all_results[arrived.spec.request_id]
                    step_tokens_used += prefill_tokens
                    new_state = start_batch_step(
                        self.model,
                        [arrived.context],
                        torch.tensor(
                            [arrived.context.input_ids],
                            dtype=torch.long,
                            device=self.device,
                        ),
                        eos_id=eos_id,
                    )
                    self._store_prefill_state(new_state)
                    self._capture_state(new_state)

                    result = all_results[
                        arrived.spec.request_id
                    ]
                    completed_on_prefill = (
                        result.finish_reason == "eos"
                        or len(result.generated_token_ids)
                        >= arrived.spec.num_tokens
                    )

                    if completed_on_prefill:
                        # EOS 已保存 KV；长度 1 的普通首 Token
                        # 还需要从 new_state 拆出单请求 KV。
                        finalize_batch_step(new_state)
                    else:
                        state = merge_batch_step_states(
                            state,
                            new_state,
                            device=self.device,
                        )
                        self._capture_state(state)

                    token_events.append(ContinuousTokenEvent(
                        step=step,
                        request_id=arrived.spec.request_id,
                        token_id=result.generated_token_ids[-1],
                        phase="prefill",
                    ))

                    # 记录这次 Prefill 的调度轨迹
                    events.append(ContinuousScheduleEvent(
                        step=step,
                        action="prefill",
                        request_ids=(arrived.spec.request_id,),
                        input_tokens=prefill_tokens,
                    ))

            # state != null && state.active_indices.length() > 0
            # 活跃请求需要处理
            if state is not None and state.active_indices:
                # 记录活跃请求的request_id
                active_request_ids = tuple(
                    state.contexts[index].request_id
                    for index in state.active_indices
                )
                decode_input_tokens = (
                    len(active_request_ids)
                    if had_active
                    else 0
                )
                # 记录 decode 事件 本步安排了哪些请求参与 Decode。
                # 这里先记录 Decode 事件，主要是为了保存本次 Decode 开始前的参与者名单, 因为 Decode 过程中可能有请求 EOS
                events.append(ContinuousScheduleEvent(
                    step=step,
                    action="decode",
                    request_ids=active_request_ids,
                    input_tokens=decode_input_tokens,
                ))
                # 只有本轮开始时就存在的 Batch，才在本步额外推进 Decode；本轮刚启动的 Batch，已经完成首 Token，不再重复推进。
                # TODO 这里有个语义问题和 Scheduler的step的定义，后面再说
                if had_active:
                    decode_lengths = {
                        request_id: len(
                            all_results[request_id].generated_token_ids
                        )
                        for request_id in active_request_ids
                    }

                    if (
                        self.max_tokens_per_step is not None
                        and step_tokens_used + decode_input_tokens
                        > self.max_tokens_per_step
                    ):
                        raise RuntimeError(
                            "Decode 超出每步 Token 预算，"
                            "说明准入预留存在错误"
                        )

                    step_tokens_used += decode_input_tokens

                    decode_one_step(
                        self.model,
                        state,
                        eos_id=eos_id,
                        paged_kv_store=self.paged_kv_store,
                    )

                    for request_id in active_request_ids:
                        result = all_results[request_id]
                        if len(result.generated_token_ids) > (
                            decode_lengths[request_id]
                        ):
                            token_events.append(ContinuousTokenEvent(
                                step=step,
                                request_id=request_id,
                                token_id=(
                                    result.generated_token_ids[-1]
                                ),
                                phase="decode",
                            ))

            # 记录是否有活跃请求在本轮step中结束
            newly_finished = []
            for request in self.requests:
                request_id = request.spec.request_id
                # finished.contains(request_id) || !all_results.contains(request_id)
                # 筛选 哪些请求需要检查是否在本轮结束
                # 先筛出“已启动但尚未结束”的请求，再判断它们是否在本轮刚结束
                if request_id in finished or request_id not in all_results:
                    continue
                # 根据request_id获取 请求的真实执行结果
                result = all_results[request_id]
                # finish_reason == "eos" || generated_token_ids.size() >= max_new_tokens
                if (
                    result.finish_reason == "eos"
                    or len(result.generated_token_ids)
                    >= request.spec.num_tokens
                ):
                    # 记录需要在本轮结束的请求
                    newly_finished.append(request_id)
            # newly_finished.size() > 0
            if newly_finished:
                # 新增 finish 事件记录
                events.append(ContinuousScheduleEvent(
                    step=step,
                    action="finish",
                    request_ids=tuple(newly_finished),
                ))
                # finished.append(newly_finished)
                # finished是set集合
                finished.update(newly_finished)

                if state is not None:
                    # 查找本轮新结束的请求的原始下标记录
                    # 哪些原始下标需要从执行状态中移除
                    finished_original_indices = {
                        request.context.original_index
                        for request in self.requests
                        if request.spec.request_id in newly_finished
                    }
                    # 把已经结束的请求从当前活跃 Batch 中移除，同时保存它们结束时的 KV 结果。
                    _remove_finished(
                        state,
                        finished_original_indices,
                    )
                for request_id in newly_finished:
                    self._release_paged_sequence(request_id)
            # 兜底，如果本轮请求都已经完成了finish事件 并且 active_indices.size() == 0
            # 当 state 存在但 active_indices 已为空，说明当前 Batch 没有活跃请求了，可以把它视为空闲。
            if state is not None and not state.active_indices:
                state = None
            # step + 1
            step += 1

        self.pending = pending
        self.waiting = waiting
        self.state = state
        self.finished = finished
        self.all_results = all_results
        self.step = step
        self.events.extend(events)
        self.token_events.extend(token_events)

        return tuple(events)
