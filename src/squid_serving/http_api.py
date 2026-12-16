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




class GenerationRequestHandler(BaseHTTPRequestHandler):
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
    def _monitored_slot(self, schedule_request):
        request_timeout = RequestTimeoutMonitor(
            scheduler=self.server.scheduler,
            request_id=schedule_request.request_id,
            timeout_seconds=self.server.request_timeout_seconds,
        )
        scheduler = self.server.scheduler
        ticket = scheduler.submit(schedule_request)
        request_timeout.start()
        acquired = False

        try:
            try:
                scheduler.acquire(ticket)
                acquired = True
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




    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        if self.path == "/v1/cancel":
            self._handle_cancel_request()
            return

        if self.path != "/v1/generate":
            self._send_json(404, {"error": "not_found"})
            return


        try:
            payload = self._read_json()
            prompt = payload.get("prompt")
            session_id = payload.get("session_id")
            max_new_tokens = payload.get("max_new_tokens", 16)

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt 必须是非空字符串")
            if session_id is not None and (
                not isinstance(session_id, str)
                or not session_id.strip()
            ):
                raise ValueError("session_id 必须是非空字符串")
            if type(max_new_tokens) is not int:
                raise ValueError("max_new_tokens 必须是整数")
            if not 1 <= max_new_tokens <= 128:
                raise ValueError("max_new_tokens 必须在 1～128 之间")



        except KeyError as error:
            self._send_json(404, {
                "error": error.args[0],
            })
            return
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return

        schedule_request = ScheduleRequest(
            request_id=uuid4().hex,
            session_id=session_id,
        )

        with self._monitored_slot(schedule_request) as (
            ticket,
            request_timeout,
        ):
            if ticket is None:
                return
            try:
                turn = self.server.session_manager.prepare_turn(
                    session_id,
                    prompt,
                )
            except KeyError as error:
                self.server.scheduler.fail(ticket)
                self._send_json(404, {
                    "request_id": schedule_request.request_id,
                    "error": error.args[0],
                })
                return

            tokenizer = self.server.tokenizer
            encoded = tokenizer.apply_chat_template(
                turn.messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            full_input_ids = encoded.input_ids.to(self.server.device)
            full_input_list = full_input_ids[0].tolist()

            reuse = resolve_cache_reuse(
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

            estimated_final_tokens = (
                    reuse.position_offset
                    + input_ids.shape[1]
                    + max(0, max_new_tokens - 1)
            )
            estimated_final_bytes = (
                    estimated_final_tokens
                    * self.server.kv_bytes_per_token
            )

            previous_bytes = (
                self.server.memory_budget.session_bytes(
                    turn.session.session_id
                )
            )
            additional_bytes = max(
                0,
                estimated_final_bytes - previous_bytes,
            )

            try:
                reservation = self.server.memory_budget.reserve(
                    additional_bytes
                )
            except MemoryBudgetExceeded as error:
                self.server.scheduler.fail(ticket)
                self._send_json(503, {
                    "request_id": schedule_request.request_id,
                    "error": "insufficient_memory",
                    "detail": str(error),
                })
                return

            self.close_connection = True
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/event-stream; charset=utf-8",
            )
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.send_header("X-Request-ID", schedule_request.request_id)
            self.end_headers()

            buffer = StreamEventBuffer(
                self.server.output_queue_size
            )
            writer = SSEWriter(
                buffer,
                self._write_sse,
                abort=self._abort_connection,
            )
            writer.start()
            processor = OutputProcessor(tokenizer)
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
                    if self.server.scheduler.is_cancelling(ticket):
                        raise RequestCancelledError(
                            schedule_request.request_id
                        )

                    try:
                        token_id = next(stream)
                    except StopIteration as stop:
                        result = stop.value
                        break

                    if self.server.scheduler.is_cancelling(ticket):
                        raise RequestCancelledError(
                            schedule_request.request_id
                        )

                    event = processor.process(token_id)
                    if event is not None:
                        writer.emit(
                            event,
                            timeout=self.server.output_put_timeout_seconds,
                        )

                assistant_output = processor.detokenizer.emitted_text
                actual_kv_bytes = kv_cache_nbytes(result.past_kv)

                if actual_kv_bytes > estimated_final_bytes:
                    raise MemoryBudgetExceeded(
                        "真实 KV 字节数超过本轮预留上限"
                    )

                if self.server.scheduler.is_cancelling(ticket):
                    raise RequestCancelledError(
                        schedule_request.request_id
                    )

                try:
                    self.server.scheduler.begin_commit(ticket)
                except ValueError as error:
                    raise RequestCancelledError(
                        schedule_request.request_id
                    ) from error


                self.server.session_manager.commit_turn(
                    turn,
                    assistant_output,
                )

                full_sequence_ids = (
                        full_input_list + result.generated_token_ids
                )
                self.server.kv_cache_manager.save(
                    turn.session.session_id,
                    SessionCacheEntry(
                        token_ids=tuple(full_sequence_ids),
                        past_kv=result.past_kv,
                        cached_token_count=result.num_computed_tokens,
                    ),
                )

                self.server.memory_budget.commit_session(
                    turn.session.session_id,
                    actual_kv_bytes,
                    reservation,
                )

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
                }), timeout=self.server.output_put_timeout_seconds)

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
                self.server.memory_budget.release_if_active(
                    reservation
                )
                writer.close()
                writer.join(timeout=1)

                if writer.thread.is_alive():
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
        super().__init__(address, GenerationRequestHandler)





