import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4
from squid_serving.scheduler import ScheduleRequest, Scheduler
import torch
from squid_serving.cache import (
    CacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from squid_serving.session import SessionManager
from squid_serving.output import OutputProcessor, sse_event
from squid_serving.runtime import stream_generation
import traceback
from squid.generate.benchmark import kv_cache_nbytes
from squid_serving.memory import (
    MemoryBudgetExceeded,
    MemoryBudgetManager,
)
from squid_serving.scheduler import RequestCancelledError
import socket

from squid_serving.sse_writer import SSEWriter
from squid_serving.stream_buffer import (
    QueueClosedError,
    QueueFullError,
    StreamEventBuffer,
)
from squid_serving.scheduler.timeout import RequestTimeoutMonitor
from contextlib import contextmanager
from squid_serving.batch_executor import (
    commit_batch_results,
    execute_batch,
    prepare_batch,
)
from squid_serving.batch_types import BatchRequestContext
from squid_serving.continuous_http import (
    ContinuousHTTPHandlerMixin,
)
from time import monotonic





def _to_milliseconds(seconds):
    return round(seconds * 1000, 3)

class GenerationRequestHandler(ContinuousHTTPHandlerMixin, BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, status: int, data: dict):
        body = json.dumps(
            data,
            ensure_ascii=False,
        ).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))

        if length <= 0 or length > 1_000_000:
            raise ValueError("请求体不能为空，且不能超过 1 MB")

        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as error:
            raise ValueError("请求体不是合法 JSON") from error

        if not isinstance(payload, dict):
            raise ValueError("JSON 顶层必须是对象")

        return payload

    def _write_sse(self, event: bytes):
        self.wfile.write(event)
        self.wfile.flush()

    def _handle_cancel_request(self):
        try:
            payload = self._read_json()
            request_id = payload.get("request_id")

            if not isinstance(request_id, str) or not request_id.strip():
                raise ValueError("request_id 必须是非空字符串")

            self.server.scheduler.cancel_request(request_id)

        except KeyError as error:
            self._send_json(404, {
                "error": error.args[0],
            })
            return
        except ValueError as error:
            self._send_json(400, {
                "error": str(error),
            })
            return
        except RuntimeError as error:
            self._send_json(409, {
                "error": str(error),
            })
            return

        state = self.server.scheduler.tracker.current_state(
            request_id
        )
        self._send_json(202, {
            "request_id": request_id,
            "status": state.value,
        })

    @contextmanager
    def _monitored_slot(self, schedule_request: ScheduleRequest):
        request_timeout = RequestTimeoutMonitor(
            scheduler=self.server.scheduler,
            request_id=schedule_request.request_id,
            timeout_seconds=self.server.request_timeout_seconds,
        )
        scheduler = self.server.scheduler
        enqueued_at = monotonic()
        started_at = None
        ticket = scheduler.submit(schedule_request)
        request_timeout.start()
        acquired = False

        try:
            try:
                scheduler.acquire(ticket)
                acquired = True
                started_at = monotonic()
            except RequestCancelledError:
                if request_timeout.expired:
                    status = 504
                    error = "request_timeout"
                else:
                    status = 409
                    error = "request_cancelled"

                self._send_json(status, {
                    "request_id": schedule_request.request_id,
                    "error": error,
                })

            try:
                yield (
                    ticket if acquired else None,
                    request_timeout,
                    enqueued_at,
                    started_at,
                )
            finally:
                if acquired:
                    scheduler.release(ticket)
        finally:
            request_timeout.close()


    def _abort_connection(self):
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

        try:
            self.connection.close()
        except OSError:
            pass

    def _write_error_event(self, writer, request_id, finish_reason):
        try:
            writer.emit(sse_event({
                "done": True,
                "request_id": request_id,
                "finish_reason": finish_reason,
            }), timeout=self.server.output_put_timeout_seconds)
        except (QueueFullError, QueueClosedError):
            writer.abort()

    def _handle_batch_generate(self):
        try:
            payload = self._read_json()
            requests = payload.get("requests")
            max_new_tokens = payload.get("max_new_tokens", 16)

            if not isinstance(requests, list) or len(requests) != 2:
                raise ValueError("requests 必须包含 2 个请求")
            if type(max_new_tokens) is not int:
                raise ValueError("max_new_tokens 必须是整数")
            if not 1 <= max_new_tokens <= 128:
                raise ValueError("max_new_tokens 必须在 1～128 之间")

            normalized = []
            for item in requests:
                if not isinstance(item, dict):
                    raise ValueError("每个请求必须是 JSON 对象")

                request_id = item.get("request_id")
                session_id = item.get("session_id")
                prompt = item.get("prompt")

                if not isinstance(request_id, str) or not request_id.strip():
                    raise ValueError("request_id 必须是非空字符串")
                if session_id is not None and (
                    not isinstance(session_id, str)
                    or not session_id.strip()
                ):
                    raise ValueError("session_id 必须是非空字符串")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt 必须是非空字符串")

                normalized.append({
                    "request_id": request_id,
                    "session_id": session_id,
                    "prompt": prompt,
                })

            if len({
                item["request_id"]
                for item in normalized
            }) != 2:
                raise ValueError("request_id 不能重复")
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return

        batch_request = ScheduleRequest(
            request_id=uuid4().hex,
            session_id=None,
        )

        with self.server.scheduler.slot(batch_request) as ticket:
            try:
                tokenizer = self.server.tokenizer
                turns = []
                contexts = []

                for index, item in enumerate(normalized):
                    turn = self.server.session_manager.prepare_turn(
                        item["session_id"],
                        item["prompt"],
                    )
                    turns.append(turn)

                    encoded = tokenizer.apply_chat_template(
                        turn.messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_tensors="pt",
                        return_dict=True,
                    )
                    contexts.append(BatchRequestContext(
                        request_id=item["request_id"],
                        session_id=turn.session.session_id,
                        original_index=index,
                        input_ids=encoded.input_ids[0].tolist(),
                    ))

                prepared = prepare_batch(
                    self.server.device,
                    self.server.kv_cache_manager,
                    contexts,
                )
                result = execute_batch(
                    self.server.model,
                    prepared,
                    max_new_tokens=max_new_tokens,
                    eos_id=tokenizer.eos_token_id,
                )

                self.server.scheduler.begin_commit(ticket)

                responses = []
                for context, turn, request, reuse in zip(
                    contexts,
                    turns,
                    result.requests,
                    prepared.reuses,
                ):
                    text = tokenizer.decode(
                        request.generated_token_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    self.server.session_manager.commit_turn(
                        turn,
                        text,
                    )
                    responses.append({
                        "request_id": context.request_id,
                        "session_id": context.session_id,
                        "generated_token_ids": (
                            request.generated_token_ids
                        ),
                        "text": text,
                        "finish_reason": request.finish_reason,
                        "num_computed_tokens": (
                            request.num_computed_tokens
                        ),
                        "reused_token_count": (
                            reuse.reused_token_count
                        ),
                    })

                commit_batch_results(
                    self.server.kv_cache_manager,
                    contexts,
                    result,
                    pad_lengths=getattr(
                        result,
                        "pad_lengths",
                        prepared.pad_lengths,
                    ),
                )

                response = {
                    "batch_id": batch_request.request_id,
                    "requests": responses,
                }
                self.server.scheduler.finish(ticket)
            except KeyError as error:
                self.server.scheduler.fail(ticket)
                self._send_json(404, {
                    "error": error.args[0],
                })
                return
            except ValueError as error:
                self.server.scheduler.fail(ticket)
                self._send_json(400, {
                    "error": str(error),
                })
                return
            except Exception as error:
                self.server.scheduler.fail(ticket)
                self.log_error("batch generation failed: %r", error)
                traceback.print_exc()
                self._send_json(500, {
                    "error": "batch_generation_failed",
                })
                return

        self._send_json(200, response)






    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        # 路径判断 cancel调用 _handle_cancel_request
        if self.path == "/v1/cancel":
            self._handle_cancel_request()
            return

        if self.path == "/v1/continuous_generate":
            self._handle_continuous_generate()
            return


        if self.path == "/v1/batch_generate":
            self._handle_batch_generate()
            return

        # 如果请求不是 generate 返回 404
        if self.path != "/v1/generate":
            self._send_json(404, {"error": "not_found"})
            return
        request_arrived_at = monotonic()

        try:
            # 读取请求的body
            payload = self._read_json()
            prompt = payload.get("prompt")
            session_id = payload.get("session_id")
            max_new_tokens = payload.get("max_new_tokens", 16)

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt 必须是非空字符串")
            # 判断session_id 非空的情况下，必须是字符串切不能全是空格
            # strip() 的作用是：去掉字符串首尾的空白字符，返回一个新字符串。
            if session_id is not None and (
                not isinstance(session_id, str)
                or not session_id.strip()
            ):
                raise ValueError("session_id 必须是非空字符串")
            if type(max_new_tokens) is not int:
                raise ValueError("max_new_tokens 必须是整数")
            if not 1 <= max_new_tokens <= 128:
                raise ValueError("max_new_tokens 必须在 1～128 之间")
        # 必要key不存在的情况下，返回error
        except KeyError as error:
            self._send_json(404, {
                "error": error.args[0],
            })
            return
        # json value解析异常
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return
        # 创建 ScheduleRequest 包括 request_id 是每次请求一个新的 uuid4
        # session_id 可能为null
        schedule_request = ScheduleRequest(
            request_id=uuid4().hex,
            session_id=session_id,
        )

        with self._monitored_slot(schedule_request) as (
                ticket,
                request_timeout,
                enqueued_at,
                started_at,
        ):
            # 表示请求在排队阶段已经因取消或超时而结束，并且响应已经发出，所以这里直接 return，不能再进入后面的生成流程。
            # ticket的创建是在 FIFOScheduler submit的时候 ticket = object()
            # ticket：Scheduler 内部使用，代表这次排队和执行资格
            if ticket is None:
                return
            # prepare_turn() 是准备本轮
            # prepare_turn 主要负责两件事，一个是session_id 为空的情况下，初始化session信息
            # 组装prompt，把当前用户的输入放入到message中, 如果session已经存在，则把用户的历史对话信息和当前的请求组合在一起
            # SessionTurn(
            #     session=session,
            #     messages=messages,
            #     user_input=user_input,
            #     committed=False, // 这个是SessionTurn的默认值 默认是false 不在prepare_turn中赋值
            # )
            try:
                turn = self.server.session_manager.prepare_turn(
                    session_id,
                    prompt,
                )
            # 这里的KeyError是捕获 InMemorySessionStore 的 get方法中主动抛出的 当session_id不存在的时候
            # 客户端指定了一个 Session，但 Store 里找不到它，返回 404。
            # session_id 非法的异常处理
            except KeyError as error:
                # 已经进入了with self._monitored_slot(schedule_request)。 当前执行槽已经由这个 ticket 占用
                self.server.scheduler.fail(ticket)
                self._send_json(404, {
                    "request_id": schedule_request.request_id,
                    "error": error.args[0],
                })
                return

            tokenizer = self.server.tokenizer
            # 编码本次请求 turn.messages 这里是 message -> token_ids
            # turn.messages
            # → 按模型的 Chat Template 组织角色与特殊标记
            # → Tokenizer 编码
            # → token_ids
            # 把多轮消息转换成模型认识的输入格式，为后面的 Prefill 做准备。
            encoded = tokenizer.apply_chat_template(
                turn.messages,
                tokenize=True,
                # add_generation_prompt=True：在输入末尾补上“助手开始回答”的提示标记，让模型知道接下来应该生成助手回复，而不是继续生成用户内容。
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            full_input_ids = encoded.input_ids.to(self.server.device)
            full_input_list = full_input_ids[0].tolist()
            # session的 kv cache处理
            # 通过 session_id 获取 kv cache manager中保存的相关kv cache
            # 这次能复用多少，还需要重新计算哪些 Token。
            reuse = resolve_cache_reuse(
                # 查找并准备可复用的 KV Cache
                self.server.kv_cache_manager.get(
                    turn.session.session_id
                ),
                full_input_list,
            )

            input_ids = torch.tensor(
                [reuse.input_ids],
                dtype=torch.long,
                device=self.server.device,
            )
            # 本轮生成结束后，整个 Session 的 KV 中最多可能有多少个 Token
            # max_new_tokens - 1 的含义是 最后一个采样出来的 Token 只作为输出返回，不会再送回模型执行下一次 Forward，因此不会进入 KV。
            estimated_final_tokens = (
                    reuse.position_offset
                    + input_ids.shape[1]
                    + max(0, max_new_tokens - 1)
            )
            # 把最大 Token 数换算成最大 KV 字节数
            # kv_bytes_per_token 是在 server创建的时候就已经计算好了
            estimated_final_bytes = (
                    estimated_final_tokens
                    * self.server.kv_bytes_per_token
            )
            # 生成之前的 kv cache 大小
            previous_bytes = (
                self.server.memory_budget.session_bytes(
                    turn.session.session_id
                )
            )
            # 预计最大kv cache 字节数 - 历史kv cache 字节数
            # 除了这个 Session 已经入账的旧 KV 之外，本轮最多还需要追加多少预算。
            additional_bytes = max(
                0,
                estimated_final_bytes - previous_bytes,
            )
            # estimated_final_bytes：最终总共最多需要多少
            # previous_bytes：这个 Session 以前已经入账多少
            # additional_bytes：本轮还需要额外预留多少

            try:
                # 申请预算额度
                # 预留成功：返回 reservation，表示本轮获得了一笔预算凭证，可以继续生成。
                # 预算不足：抛出 MemoryBudgetExceeded，将请求标记为 FAILED，返回 HTTP 503 insufficient_memory。
                reservation = self.server.memory_budget.reserve(
                    additional_bytes
                )
            except MemoryBudgetExceeded as error:
                # 预算申请失败也必须释放 ticket 对应的执行槽
                self.server.scheduler.fail(ticket)
                self._send_json(503, {
                    "request_id": schedule_request.request_id,
                    "error": "insufficient_memory",
                    "detail": str(error),
                })
                return
            # 这次生成响应结束后，关闭当前 HTTP 连接，不再复用它处理下一个请求。
            self.close_connection = True
            # 建立连接
            # → 返回 SSE 响应头
            # → 持续写入 Token 事件
            # → 写入 done 或错误事件
            # → 请求处理结束
            # → 关闭连接
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/event-stream; charset=utf-8",
            )
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            # close_connection = True：告诉服务端 Handler，完成后关闭
            # Connection: close：告诉客户端，这条连接不会继续复用
            self.send_header("Connection", "close")
            self.send_header("X-Request-ID", schedule_request.request_id)
            self.end_headers()
            # 有界流式事件队列 可以用于控制上下游的速率匹配。它缓冲的是这次请求即将发送的 SSE 事件：
            # 生成端生产事件
            # → buffer 暂存事件
            # → SSEWriter 消费事件并写入客户端
            buffer = StreamEventBuffer(
                self.server.output_queue_size
            )
            # sse流式输出的执行类。异步的，负责从buffer中获取需要写入sse的事件，类似消费端
            # SSEWriter 使用独立的后台线程消费队列
            writer = SSEWriter(
                buffer,
                self._write_sse,
                abort=self._abort_connection,
            )
            writer.start()
            # 输出处理器
            # token_id
            #    ↓
            # IncrementalDetokenizer
            #    ↓
            # 得到本次新增的文本 delta
            #    ↓
            # 封装成 SSE 事件字节
            processor = OutputProcessor(tokenizer)

            first_token_at = None
            last_token_at = None
            prefill_seconds = 0.0
            decode_seconds = 0.0


            # 包含 yield 的函数，被调用时不会立刻执行函数体，而是先返回一个生成器对象。
            # 真正可以拿到 yield的返回的方式是 next(stream)
            # 生成器里的 return 用来结束迭代，返回值放在 StopIteration.value 中
            #Python yield / next ≈ Java 单线程 Iterator 的状态式拉取
            #Python StreamEventBuffer + 两个线程 ≈ Java 有界 BlockingQueue 的生产者 / 消费者
            stream = stream_generation(
                self.server.model,
                input_ids,
                max_new_tokens=max_new_tokens,
                eos_id=tokenizer.eos_token_id,
                past_kv=reuse.past_kv,
                position_offset=reuse.position_offset,
            )

            try:
                while True:
                    # 每次调用 next(stream) 推动下一次模型计算之前 检查是否已经进入 CANCELLING
                    # → 如果是，抛出 RequestCancelledError
                    # → 不再开始下一次 Forward
                    if self.server.scheduler.is_cancelling(ticket):
                        raise RequestCancelledError(
                            schedule_request.request_id
                        )
                    # 调用next(stream) 获取每次输出
                    next_started_at = monotonic()
                    try:
                        token_id = next(stream)
                    except StopIteration as stop:
                        result = stop.value
                        break
                    next_finished_at = monotonic()

                    if first_token_at is None:
                        first_token_at = next_finished_at
                        prefill_seconds = (
                            next_finished_at - next_started_at
                        )
                    else:
                        decode_seconds += (
                            next_finished_at - next_started_at
                        )

                    last_token_at = next_finished_at


                    # 单次生成之后 再次检查是否已经进入了 CANCELLING 类似对于整个generate过程增加了一个切面，再调用前和调用后都检查一下
                    # 显式写出的两个取消观察点
                    """
                    next(stream) 前
                    → 如果已经取消，不再启动新的模型计算
                    
                    next(stream)
                    → 推动生成器执行，得到一个 token_id
                    → 或捕获 StopIteration，取出最终 result
                    
                    next(stream) 后
                    → 如果 Forward 期间收到取消，不再处理这个新 Token
                    """
                    if self.server.scheduler.is_cancelling(ticket):
                        raise RequestCancelledError(
                            schedule_request.request_id
                        )
                    # 把生成的 token_id 封装一个event
                    # processor.process 它先进行增量解码，只有产生了新的可发送文本，才封装成事件。因此 event 可能是 None，这时不需要投递。
                    event = processor.process(token_id)
                    if event is not None:
                        # 把事件提交给 SSEWriter
                        # writer.emit()
                        # → 将事件放入 buffer
                        # → SSEWriter 后台线程取出
                        # → 真正写入 socket
                        writer.emit(
                            event,
                            # 队列已满时，生产者等待空位的时间
                            timeout=self.server.output_put_timeout_seconds,
                        )
                # 本轮助手已经解码出的完整文本 它会在后面提交 Session 时作为 assistant 消息保存
                assistant_output = processor.detokenizer.emitted_text
                # 根据最终真实的 past_kv 张量，计算整个 Session 当前 KV Cache 的实际字节数
                actual_kv_bytes = kv_cache_nbytes(result.past_kv)
                # 这里，有点奇怪，不过第一版先这样，我理解这种不应该在结束后再检查
                # 防御性检查
                if actual_kv_bytes > estimated_final_bytes:
                    raise MemoryBudgetExceeded(
                        "真实 KV 字节数超过本轮预留上限"
                    )
                # 也就是生成结束后的最后一次取消检查点
                # 生成结束后、尝试提交之前的最后一次显式取消检查
                if self.server.scheduler.is_cancelling(ticket):
                    raise RequestCancelledError(
                        schedule_request.request_id
                    )
                # 状态机流转，开始提交本轮生成的结果
                # begin_commit() 是获得提交资格、建立提交边界
                # 状态从 RUNNING -> COMMITTING
                try:
                    self.server.scheduler.begin_commit(ticket)
                except ValueError as error:
                    raise RequestCancelledError(
                        schedule_request.request_id
                    ) from error

                # 提交本轮的文本对话历史 是文本 kv cache和预算在后面分别处理
                self.server.session_manager.commit_turn(
                    turn,
                    assistant_output,
                )
                # session_id的全量token_id list
                # full_sequence_ids 记录逻辑上的完整序列，但不一定全部都已经进入 KV Cache。
                full_sequence_ids = (
                        full_input_list + result.generated_token_ids
                )
                # 本轮新增的kv cache保存 第一版本好像是全量覆盖了 kv cache
                # 按 session_id 整体替换旧的 CacheEntry，不是只保存一个增量片段。
                self.server.kv_cache_manager.save(
                    turn.session.session_id,
                    SessionCacheEntry(
                        token_ids=tuple(full_sequence_ids),
                        past_kv=result.past_kv,
                        cached_token_count=result.num_computed_tokens,
                    ),
                )
                # 内存账本提交，用于记录实际上的kv cache bytes
                # reservation 一开始申请的预算凭证
                # 更新内存账本中该 Session 的已用 KV 空间
                # commit_session() 主要做三件事：
                # 1 校验真实 KV 没有超过本轮允许的上限；
                # 2 更新该 Session 的实际 KV 入账值；
                # 3 将本轮 reservation 从“待提交的预留”中移除。
                self.server.memory_budget.commit_session(
                    turn.session.session_id,
                    actual_kv_bytes,
                    reservation,
                )

                finished_at = monotonic()
                output_token_count = len(
                    result.generated_token_ids
                )

                if output_token_count > 1:
                    tpot_seconds = (
                        (last_token_at - first_token_at)
                        / (output_token_count - 1)
                    )
                else:
                    tpot_seconds = None

                generation_seconds = max(
                    0.0,
                    last_token_at - started_at,
                )
                output_tokens_per_second = (
                    output_token_count / generation_seconds
                    if generation_seconds > 0
                    else None
                )

                timing_ms = {
                    "enqueue": _to_milliseconds(
                        enqueued_at - request_arrived_at
                    ),
                    "start": _to_milliseconds(
                        started_at - request_arrived_at
                    ),
                    "first_token": _to_milliseconds(
                        first_token_at - request_arrived_at
                    ),
                    "finish": _to_milliseconds(
                        finished_at - request_arrived_at
                    ),
                    "queue": _to_milliseconds(
                        started_at - enqueued_at
                    ),
                    "prefill": _to_milliseconds(
                        prefill_seconds
                    ),
                    "decode": _to_milliseconds(
                        decode_seconds
                    ),
                    "ttft": _to_milliseconds(
                        first_token_at - request_arrived_at
                    ),
                    "tpot": (
                        _to_milliseconds(tpot_seconds)
                        if tpot_seconds is not None
                        else None
                    ),
                }

                # 提交生成结束后的写入事件，类似生成结束后的汇总信息
                # 结果已经提交，现在向客户端投递本轮完成事件和统计信息。
                writer.emit(sse_event({
                    "done": True,
                    "session_id": turn.session.session_id,
                    "request_id": schedule_request.request_id,
                    "finish_reason": result.finish_reason,
                    "num_computed_tokens": result.num_computed_tokens,
                    "reused_token_count": reuse.reused_token_count,
                    "kv_cache_bytes": actual_kv_bytes,
                    "budget_available_bytes": (
                        self.server.memory_budget.available_bytes
                    ),
                    "timing_ms": timing_ms,
                    "output_tokens_per_second": (
                        output_tokens_per_second
                    ),
                }), timeout=self.server.output_put_timeout_seconds)

                # 状态机更新 流转到 FINISH 状态，本轮对话结束
                # COMMITTING → FINISHED 表示 本轮请求已经成功完成，包括结果提交和 done 事件投递。
                self.server.scheduler.finish(ticket)

            except (BrokenPipeError, ConnectionResetError):
                if not self.server.scheduler.is_cancelling(ticket):
                    try:
                        self.server.scheduler.cancel(ticket)
                    except RuntimeError:
                        self.server.scheduler.fail(ticket)
                return

            except RequestCancelledError:
                finish_reason = "timeout" if request_timeout.expired else "cancelled"
                try:
                    self._write_error_event(writer, schedule_request.request_id, finish_reason,)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            except QueueFullError:
                if not self.server.scheduler.is_cancelling(ticket):
                    self.server.scheduler.fail(ticket)
                writer.abort()

            except QueueClosedError:
                if not self.server.scheduler.is_cancelling(ticket):
                    try:
                        self.server.scheduler.cancel(ticket)
                    except RuntimeError:
                        self.server.scheduler.fail(ticket)
                writer.abort()


            except Exception as error:
                self.server.scheduler.fail(ticket)
                self.log_error("generation failed: %r", error)
                traceback.print_exc()
                try:
                    self._write_error_event(writer, schedule_request.request_id, "error")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                # 释放申请的预算凭证，之前不是处理过 memory_budget么
                # 无论成功还是异常，都收掉预算和 Writer，避免遗留后台工作。
                self.server.memory_budget.release_if_active(
                    # 凭证还在活动预留里就释放；已经被提交结算了，就不要重复释放。
                    reservation
                )
                # 先优雅关闭，实在不行再中止
                # writer.close() 关闭的是队列，不是线程
                # 表示不再接受新事件，并唤醒等待中的生产者和消费者。
                # 如果队列里还有事件，SSEWriter 会先把它们消费完；当队列已空且已关闭时，buffer.get() 抛出 QueueClosedError，Writer 线程正常退出。
                writer.close()
                # 是等待后台线程结束 当前请求线程最多等待 1 秒，让 SSEWriter 把剩余事件写完并退出。
                writer.join(timeout=1)
                # 等待 1 秒后线程仍未退出，通常说明它可能卡在网络写入等位置，不能再继续等。
                if writer.thread.is_alive():
                    # abort会做一下动作:
                    # 关闭 buffer
                    # → 调用 _abort_connection()
                    # → shutdown / close socket
                    # → 尝试让阻塞中的 Writer 尽快退出
                    writer.abort()
                    writer.join(timeout=1)

    def do_DELETE(self):
        prefix = "/v1/sessions/"
        suffix = "/cache"

        if not self.path.startswith(prefix) or not self.path.endswith(suffix):
            self._send_json(404, {"error": "not_found"})
            return

        session_id = self.path[len(prefix):-len(suffix)]

        if not session_id:
            self._send_json(404, {"error": "not_found"})
            return

        schedule_request = ScheduleRequest(
            request_id=uuid4().hex,
            session_id=session_id,
        )

        with self.server.scheduler.slot(schedule_request) as ticket:
            try:
                self.server.session_manager.store.get(session_id)
            except KeyError as error:
                self.server.scheduler.fail(ticket)
                self._send_json(404, {
                    "request_id": schedule_request.request_id,
                    "error": error.args[0],
                })
                return

            deleted_entry = self.server.kv_cache_manager.get(
                session_id
            )
            released_bytes = (
                self.server.memory_budget.release_session(
                    session_id
                )
            )

            if deleted_entry is not None:
                self.server.kv_cache_manager.delete(session_id)


            self._send_json(200, {
                "session_id": session_id,
                "cache_deleted": deleted_entry is not None,
                "released_bytes": released_bytes,
                "budget_available_bytes": (
                    self.server.memory_budget.available_bytes
                ),
            })
            self.server.scheduler.finish(ticket)


class ModelHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address,
        model,
        tokenizer,
        device,
        session_manager: SessionManager,
        kv_cache_manager: CacheManager,
        scheduler: Scheduler,
        memory_budget: MemoryBudgetManager,
        kv_bytes_per_token: int,
        output_queue_size: int = 64,
        output_put_timeout_seconds: float = 1.0,
        request_timeout_seconds: float = 30.0,
        continuous_dispatcher=None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.session_manager = session_manager
        self.kv_cache_manager = kv_cache_manager
        self.scheduler = scheduler
        self.memory_budget = memory_budget
        self.kv_bytes_per_token = kv_bytes_per_token
        self.output_queue_size = output_queue_size
        self.output_put_timeout_seconds = output_put_timeout_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.continuous_dispatcher = continuous_dispatcher
        super().__init__(address, GenerationRequestHandler)
        if self.continuous_dispatcher is not None:
            self.continuous_dispatcher.worker.start()
            self.continuous_dispatcher.start()


    def server_close(self):
        try:
            if self.continuous_dispatcher is not None:
                try:
                    self.continuous_dispatcher.close()
                finally:
                    self.continuous_dispatcher.worker.close()
        finally:
            super().server_close()





