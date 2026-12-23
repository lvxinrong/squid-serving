import queue

import pytest

from squid_serving.batch_runtime import BatchRequestResult
from squid_serving.batch_types import BatchRequestContext
from squid_serving.scheduler.continuous_dispatcher import (
    ContinuousOutputDispatcher,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousTokenEvent,
)


class FakeWorker:
    def __init__(self):
        self.token_events = queue.Queue()
        self.completions = queue.Queue()
        self.submissions = []
        self.cancelled = []

    def submit(self, **kwargs):
        self.submissions.append(kwargs)

    def cancel(self, request_id):
        self.cancelled.append(request_id)

    def get_token_event(self, timeout=None):
        return self.token_events.get(timeout=timeout)

    def get_completion(self, timeout=None):
        return self.completions.get(timeout=timeout)


def test_dispatcher_overflow_cancels_only_slow_request():
    worker = FakeWorker()
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=1,
    )

    channel_a = dispatcher.submit(
        request_id="A",
        session_id="session-A",
        input_ids=[1],
        num_tokens=3,
    )
    channel_b = dispatcher.submit(
        request_id="B",
        session_id="session-B",
        input_ids=[5],
        num_tokens=3,
    )
    dispatcher.start()

    try:
        worker.token_events.put(ContinuousTokenEvent(
            step=0,
            request_id="A",
            token_id=2,
            phase="prefill",
        ))
        worker.token_events.put(ContinuousTokenEvent(
            step=1,
            request_id="A",
            token_id=3,
            phase="decode",
        ))
        worker.token_events.put(ContinuousTokenEvent(
            step=0,
            request_id="B",
            token_id=6,
            phase="prefill",
        ))

        assert channel_a.overflowed.wait(timeout=2)

        token_a = channel_a.get_token(timeout=2)
        token_b = channel_b.get_token(timeout=2)

        assert token_a.token_id == 2
        assert token_b.token_id == 6
        assert channel_b.overflowed.is_set() is False

        # A 的第二个 Token 因队列溢出被显式丢弃。
        with pytest.raises(queue.Empty):
            channel_a.get_token(timeout=0.05)

        context_a = BatchRequestContext(
            request_id="A",
            session_id="session-A",
            original_index=0,
            input_ids=[1],
        )
        result_a = BatchRequestResult(
            generated_token_ids=[2, 3],
            past_kv=None,
            num_computed_tokens=2,
            finish_reason="cancelled",
        )
        worker.completions.put((context_a, result_a))

        completed_context, completed_result = (
            channel_a.get_completion(timeout=2)
        )
        assert completed_context.request_id == "A"
        assert completed_result.finish_reason == "cancelled"
    finally:
        dispatcher.close()

    assert worker.cancelled == ["A"]
    assert len(worker.submissions) == 2
