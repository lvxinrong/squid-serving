from collections import deque
from threading import Condition
from time import monotonic

class QueueFullError(Exception):
    pass

class QueueClosedError(Exception):
    pass

# 实现背压的流式event缓冲区
class StreamEventBuffer:
    def __init__(self, maxsize: int):
        if maxsize <= 0:
            raise ValueError("maxsize 必须大于 0")
        # 队列中最多同时暂存多少条事件，不是本次响应允许产生的总事件数。
        self._maxsize = maxsize
        # event的集合 双端队列 按 FIFO 保存待消费事件的 deque。
        self._items = deque()
        # 当前缓冲区的状态 表示缓冲区已进入关闭状态，不再接受新事件；关闭时队列里仍可能有尚未消费完的事件。
        self._closed = False
        # 当前缓冲区的条件锁
        # 既保护 _items / _closed，也负责生产者和消费者在“队满、队空、关闭”时的等待与唤醒。
        self._condition = Condition()

    # 压入event事件
    def put(self, item, timeout=None):
        # 等待截止时间 = monotonic() + timeout
        deadline = None if timeout is None else monotonic() + timeout
        with self._condition:
            # 如果暂存事件数量 >= maxsize 并且当前缓冲区没有关闭
            while len(self._items) >= self._maxsize and not self._closed:
                # 得到 deadline - monotonic() 的值，如果小于0 就是0
                # remaining 每次都基于同一个 deadline 重新计算，所以多次被唤醒时，不会每次重新获得一段完整的 timeout。整个等待过程共享同一个截止时间。
                remaining = self._remaining(deadline)
                # 如果等待时间超过了deadline 抛出异常，意味着在timeout时间内 队列仍然是满的
                if remaining is not None and remaining <= 0:
                    raise QueueFullError("输出队列已满，写入超时")
                # 如果 remaining > 0 意味着还没超过指定的timeout 所以继续等待
                self._condition.wait(remaining)
            # 先检查缓冲区状态，如果已关闭就不在接受新的put请求
            # 这里是是两种情况的拒绝
            # 1. 路径一：进入 put() 时就已经关闭
            # 2. 等待队列空位时被关闭
            if self._closed:
                raise QueueClosedError("输出队列已关闭")
            # 事件进入缓冲区
            self._items.append(item)
            # 唤醒可能正在等待“队列非空”的消费者，让它可以来取事件。
            self._condition.notify_all()

    # 消费事件 也有超时时间可选项
    # put() 和 get() 共用同一个 Condition，因为它们操作的是同一份共享状态
    def get(self, timeout=None):
        deadline = None if timeout is None else monotonic() + timeout
        with self._condition:
            # 如果队列为空 且 缓冲区没有被关闭
            while not self._items and not self._closed:
                # 计算新的remaining时间
                remaining = self._remaining(deadline)

                if remaining is not None and remaining <= 0:
                    return None

                self._condition.wait(remaining)
            # 如果 items里面有事件，可以进行get操作
            # 这里没有和put一样判断close是为了保持优雅关闭
            # 关闭后不会立刻丢弃队列里已有的事件。
            if self._items:
                # 从队列头取值
                item = self._items.popleft()
                # 取了之后，可能还有其他阻塞在put上的线程
                # 后面可以考虑两个condition来分别阻塞put和get
                self._condition.notify_all()
                return item
            # 停止接受新输入，同时让已经缓冲的事件有机会正常消费完；只有队列为空且已关闭时，才通过 QueueClosedError 让消费者退出。
            raise QueueClosedError("输出队列已关闭")

    # 关闭缓冲区
    def close(self):
        with self._condition:
            self._closed = True
            # 关闭的时候也需要唤醒所有的阻塞线程，进入关闭流程
            self._condition.notify_all()

    # 计算还剩多少时间到deadline
    def _remaining(self, deadline):
        if deadline is None:
            return None

        return max(0.0, deadline - monotonic())
