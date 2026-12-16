from threading import Event, Thread

import pytest

from squid_serving.stream_buffer import (
    StreamEventBuffer,
    QueueClosedError,
    QueueFullError,
)


def test_queue_preserves_fifo_order():
    queue = StreamEventBuffer(2)

    queue.put("A")
    queue.put("B")

    assert queue.get() == "A"
    assert queue.get() == "B"


def test_put_waits_until_consumer_frees_space():
    queue = StreamEventBuffer(1)
    queue.put("A")
    second_written = Event()

    def write_second():
        queue.put("B", timeout=1)
        second_written.set()

    thread = Thread(target=write_second)
    thread.start()

    assert not second_written.wait(0.1)
    assert queue.get() == "A"
    assert second_written.wait(1)
    assert queue.get() == "B"

    thread.join(timeout=1)
    assert not thread.is_alive()


def test_put_timeout_raises_queue_full():
    queue = StreamEventBuffer(1)
    queue.put("A")

    with pytest.raises(QueueFullError, match="写入超时"):
        queue.put("B", timeout=0.01)


def test_close_wakes_blocked_put_and_get():
    put_queue = StreamEventBuffer(1)
    put_queue.put("A")
    get_queue = StreamEventBuffer(1)

    put_started = Event()
    get_started = Event()
    put_errors = []
    get_errors = []

    def blocked_put():
        put_started.set()
        try:
            put_queue.put("B")
        except QueueClosedError as error:
            put_errors.append(error)

    def blocked_get():
        get_started.set()
        try:
            get_queue.get()
        except QueueClosedError as error:
            get_errors.append(error)

    put_thread = Thread(target=blocked_put)
    get_thread = Thread(target=blocked_get)

    put_thread.start()
    get_thread.start()

    assert put_started.wait(1)
    assert get_started.wait(1)

    put_queue.close()
    get_queue.close()

    put_thread.join(timeout=1)
    get_thread.join(timeout=1)

    assert not put_thread.is_alive()
    assert not get_thread.is_alive()
    assert len(put_errors) == 1
    assert len(get_errors) == 1
