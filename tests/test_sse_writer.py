from threading import Event

import pytest

from squid_serving.sse_writer import SSEWriter
from squid_serving.stream_buffer import (
    QueueFullError,
    StreamEventBuffer,
)


def test_writer_emits_events_in_order():
    buffer = StreamEventBuffer(2)
    written = []
    writer = SSEWriter(buffer, written.append)
    writer.start()

    writer.emit("A")
    writer.emit("B")
    writer.close()
    writer.join(timeout=1)

    assert written == ["A", "B"]


def test_slow_writer_causes_backpressure_without_silent_drop():
    buffer = StreamEventBuffer(1)
    started = Event()
    release = Event()
    written = []

    def slow_write(event):
        if event == "A":
            started.set()
            release.wait(1)
        written.append(event)

    writer = SSEWriter(buffer, slow_write)
    writer.start()

    writer.emit("A")
    assert started.wait(1)

    writer.emit("B")

    with pytest.raises(QueueFullError, match="写入超时"):
        writer.emit("C", timeout=0.01)

    writer.close()
    release.set()
    writer.join(timeout=1)

    assert written == ["A", "B"]


def test_writer_error_is_reported_to_producer():
    buffer = StreamEventBuffer(1)
    failed = Event()

    def failing_write(event):
        failed.set()
        raise ConnectionResetError("client disconnected")

    writer = SSEWriter(buffer, failing_write)
    writer.start()

    writer.emit("A")

    assert failed.wait(1)
    assert len(writer.errors) == 1

    with pytest.raises(ConnectionResetError):
        writer.emit("B")

