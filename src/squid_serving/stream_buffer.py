from collections import deque
from threading import Condition
from time import monotonic

class QueueFullError(Exception):
    pass

class QueueClosedError(Exception):
    pass

class StreamEventBuffer:
    def __init__(self, maxsize: int):
        if maxsize <= 0:
            raise ValueError("maxsize 必须大于 0")

        self._maxsize = maxsize
        self._items = deque()
        self._closed = False
        self._condition = Condition()

    def put(self, item, timeout=None):
        deadline = None if timeout is None else monotonic() + timeout
        with self._condition:
            while len(self._items) >= self._maxsize and not self._closed:
                remaining = self._remaining(deadline)

                if remaining is not None and remaining <= 0:
                    raise QueueFullError("输出队列已满，写入超时")

                self._condition.wait(remaining)

            if self._closed:
                raise QueueClosedError("输出队列已关闭")

            self._items.append(item)
            self._condition.notify_all()


    def get(self, timeout=None):
        deadline = None if timeout is None else monotonic() + timeout
        with self._condition:
            while not self._items and not self._closed:
                remaining = self._remaining(deadline)

                if remaining is not None and remaining <= 0:
                    return None

                self._condition.wait(remaining)

            if self._items:
                item = self._items.popleft()
                self._condition.notify_all()
                return item

            raise QueueClosedError("输出队列已关闭")

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _remaining(self, deadline):
        if deadline is None:
            return None

        return max(0.0, deadline - monotonic())
