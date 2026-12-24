import queue
import traceback
from uuid import uuid4

from squid_serving.batch_padding import remove_left_padding
from squid_serving.cache import SessionCacheEntry
from squid_serving.output import OutputProcessor, sse_event
from squid_serving.sse_writer import SSEWriter
from squid_serving.stream_buffer import (
    QueueClosedError,
    QueueFullError,
    StreamEventBuffer,
)
from threading import Timer



class ContinuousHTTPHandlerMixin:
    def _handle_continuous_generate(self):
        dispatcher = self.server.continuous_dispatcher
        if dispatcher is None:
            self._send_json(503, {
                "error": "continuous_serving_unavailable",
            })
            return

        try:
            payload = self._read_json()
            prompt = payload.get("prompt")
            max_new_tokens = payload.get("max_new_tokens", 16)

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt 必须是非空字符串")
            if type(max_new_tokens) is not int:
                raise ValueError("max_new_tokens 必须是整数")
            if not 1 <= max_new_tokens <= 128:
                raise ValueError("max_new_tokens 必须在 1～128 之间")
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return

        request_id = uuid4().hex
        turn = self.server.session_manager.prepare_turn(None, prompt)
        encoded = self.server.tokenizer.apply_chat_template(
            turn.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = encoded.input_ids[0].tolist()

        try:
            channel = dispatcher.submit(
                request_id=request_id,
                session_id=turn.session.session_id,
                input_ids=input_ids,
                num_tokens=max_new_tokens,
            )
        except RuntimeError:
            self._send_json(503, {
                "error": "continuous_serving_unavailable",
            })
            return

        request_timeout = Timer(
            self.server.request_timeout_seconds,
            lambda: dispatcher.worker.cancel(
                request_id,
                finish_reason="timeout",
            ),
        )
        request_timeout.daemon = True
        request_timeout.start()


        writer = None
        try:
            self.close_connection = True
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/event-stream; charset=utf-8",
            )
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.send_header("X-Request-ID", request_id)
            self.end_headers()

            writer = SSEWriter(
                StreamEventBuffer(
                    self.server.output_queue_size
                ),
                self._write_sse,
                abort=self._abort_connection,
                on_error=lambda error: (
                    dispatcher.worker.cancel(request_id)
                ),
            )
            writer.start()
            processor = OutputProcessor(
                self.server.tokenizer
            )
        except Exception:
            request_timeout.cancel()
            dispatcher.worker.cancel(request_id)
            if writer is not None:
                writer.abort()
            raise


        try:
            while True:
                output_type, output = self._next_continuous_output(
                    channel
                )

                if output_type == "completion":
                    context, result = output
                    break

                self._emit_continuous_token(
                    writer,
                    processor,
                    output,
                )

            if result.finish_reason in {"length", "eos"}:
                physical_length = result.past_kv[0][0].shape[2]
                pad_length = (
                    physical_length - result.num_computed_tokens
                )
                past_kv = remove_left_padding(
                    result.past_kv,
                    pad_length,
                )

                self.server.session_manager.commit_turn(
                    turn,
                    processor.detokenizer.emitted_text,
                )
                self.server.kv_cache_manager.save(
                    context.session_id,
                    SessionCacheEntry(
                        token_ids=tuple(
                            context.input_ids
                            + result.generated_token_ids
                        ),
                        past_kv=past_kv,
                        cached_token_count=(
                            result.num_computed_tokens
                        ),
                    ),
                )

            done = {
                "done": True,
                "request_id": request_id,
                "session_id": context.session_id,
                "finish_reason": result.finish_reason,
                "num_computed_tokens": result.num_computed_tokens,
                "reused_token_count": 0,
            }
            if channel.overflowed.is_set():
                done["error"] = "output_overflow"

            writer.emit(
                sse_event(done),
                timeout=self.server.output_put_timeout_seconds,
            )
        except (
            BrokenPipeError,
            ConnectionResetError,
            QueueFullError,
            QueueClosedError,
        ):
            dispatcher.worker.cancel(request_id)
            writer.abort()
        except Exception as error:
            dispatcher.worker.cancel(request_id)
            self.log_error(
                "continuous generation failed: %r",
                error,
            )
            traceback.print_exc()
            try:
                self._write_error_event(
                    writer,
                    request_id,
                    "error",
                )
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            request_timeout.cancel()
            writer.close()
            writer.join(timeout=1)
            if writer.thread.is_alive():
                writer.abort()
                writer.join(timeout=1)

    def _next_continuous_output(self, channel):
        while True:
            try:
                return "token", channel.get_token(timeout=0.05)
            except queue.Empty:
                pass

            try:
                return (
                    "completion",
                    channel.get_completion(timeout=0),
                )
            except queue.Empty:
                continue

    def _emit_continuous_token(
        self,
        writer,
        processor,
        token_event,
    ):
        event = processor.process(token_event.token_id)
        if event is not None:
            writer.emit(
                event,
                timeout=self.server.output_put_timeout_seconds,
            )
