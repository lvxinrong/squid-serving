from collections import deque
from threading import Condition

from squid_serving.scheduler.base import (
    ScheduleRequest,
    Scheduler,
)
from squid_serving.scheduler.state import (
    RequestCancelledError,
    RequestState,
    RequestStateTracker,
)


class FIFOScheduler(Scheduler):
    def __init__(self, tracker: RequestStateTracker | None = None):
        # fifo的条件变量
        # Condition 是 Python threading 里的条件变量，用于多个线程之间的等待与唤醒。
        # 1. 用锁保护共享数据
        # 2. 条件不满足时，让线程等待；条件可能满足时，唤醒线程
        self._condition = Condition()
        # deque 是 Python collections 提供的双端队列，两端都可以高效添加和删除元素。
        self._waiting = deque()
        # 当前正在占用执行槽的 ticket。类似AQS中的那个ownThread 表示当前持有锁的线程，
        # 这里就表示占用了执行槽的 ticket
        # 当前只有一个 _running，所以模型执行是单槽串行，不是一个执行列表。
        self._running = None
        # 当前仍活跃的 ticket → request_id 映射：
        # {
        #     ticket_1: "request-id-1",
        #     ticket_2: "request-id-2",
        # }
        # 主要用途是 Scheduler 手里只有 ticket 时，通过它找到对应的 request_id。
        self._tickets = {}
        # 在 WAITING 阶段被取消，需要让 acquire() 感知并抛出异常的 ticket 映射。
        # 该请求线程从 wait() 醒来后，会通过 _cancelled 发现自己已被取消：取消通知暂存区，取出后就删除，不是完整取消历史。
        self._cancelled = {}
        # RequestStateTracker 是请求状态记录器与状态迁移校验器
        # 它内部主要保存两份数据：
        # _states：
        # request_id → 当前 RequestState
        # _history：
        # request_id → 每次状态迁移的记录
        self._tracker = tracker or RequestStateTracker()
    """
    正常请求的声明周期:
        1. submit()
           注册 request_id、创建 ticket、加入等待队列
        
        2. acquire()
           等待执行槽、从 WAITING 进入 RUNNING
        
        3. finish()
           正常完成，进入 FINISHED
        
        4. _complete()
           看 finish() 和 fail() 共用的终态处理
        
        5. fail()
           与 finish() 对照，理解 FAILED
        
        6. release()
           归还执行槽、清理 ticket、唤醒排队请求
        
        7. base.py 的 slot()
           看 finally 如何保证 release() 一定执行
    """
    def submit(self, request: ScheduleRequest):
        # 每次一个新的调度请求调用 submit()，都会直接创建一个新的独立 ticket
        # 也可以认为请求先通过 submit 获取凭证
        ticket = object()
        # with self._condition:
        # 进入 with 时，会尝试获取 Condition 内部的锁：
        #   锁空闲：当前线程获得锁，继续执行；
        #   锁被其他线程持有：当前线程等待，直到能够取得锁；
        #   离开 with：自动释放锁。
        with self._condition:
            # 注册当前的request_id 到 RequestStateTracker
            # RequestStateTracker 内部有一个 lock 这里其实是获取了两个锁
            # self._condition
            # → Scheduler 的锁，保护 _waiting、_running、_tickets 等调度状态
            # self._tracker._lock
            # → RequestStateTracker 自己的锁，保护 _states 和 _history
            # Scheduler 锁保护“请求如何排队和执行”，Tracker 锁保护“请求状态如何记录”。两层可以嵌套，但各自守护不同的数据。
            self._tracker.register(request.request_id)
            # 保存 当前仍活跃的 ticket → request_id 映射：
            self._tickets[ticket] = request.request_id
            # 当前凭证进入到队列中
            self._waiting.append(ticket)
        # 返回调用方新申请成功的凭证
        return ticket

    # 先处理取消，再等待执行槽和 FIFO 队首，最后以原子调度过程完成状态迁移、出队和执行槽占有。
    def acquire(self, ticket):
        # 保护调度器
        with self._condition:
            # 检查是否有取消事件 if ticket in self._cancelled
            self._raise_if_cancelled(ticket)
            # 这里判断两个条件
            # 如果_running != None 证明当前执行槽位已经被ticket占据
            # 或者 self._waiting[0] is not ticket 当前队首的 ticket，不是正在调用 acquire() 的这张 ticket。
            # 满足的情况下，阻塞当前请求，并在通过_condition.notify_all() 之后 再判断一次是有对应的取消事件
            # 只要“执行槽不为空”或者“队首不是自己”中的任意一个成立，就阻塞。
            # 退出 while 时，已经证明队首就是自己
            while (
                self._running is not None
                or self._waiting[0] is not ticket
            ):
                self._condition.wait()
                self._raise_if_cancelled(ticket)
            # 通过传入的ticket获取对应的request_id
            request_id = self._tickets[ticket]
            # 更新当前ticket的状态 进入到 RUNNING 状态
            self._tracker.transition(
                request_id,
                RequestState.RUNNING,
            )
            # 等待队列中出队，因为已经获取到执行权限了
            self._waiting.popleft()
            # 把当前ticket设置成已经占了调度器执行槽位的标记。
            self._running = ticket

    # 请求离开 with 执行范围时，由 finally 调用 release；成功、失败和取消路径都可能执行
    def release(self, ticket):
        with self._condition:
            # 防止被其他ticket释放，这里校验的是 ticket 是否占有执行槽，不检查线程身份
            if self._running is not ticket:
                raise RuntimeError("只能释放当前正在执行的 ticket")
            # 通过凭证获取 request_id
            request_id = self._tickets.get(ticket)

            if request_id is not None:
                # 通过当前的request_id 来获取当前请求在状态机中的状态
                # 我觉得命名改成 current_request_state 更为贴切
                # 状态属于 Request，不属于 Ticket
                current_request_state = self._tracker.current_state(request_id)
                # 这里是在确保，只有 CANCELLING -> CANCELLED 路径
                # 表示执行结束、准备归还执行槽时，如果请求之前已经被取消，就在这一刻把它落成最终状态：
                if current_request_state == RequestState.CANCELLING:
                    # 如果请求已经进入 CANCELLING，就在归还执行槽时完成 CANCELLING → CANCELLED
                    # 只有 CANCELLING 会在 release() 中被落成 CANCELLED；FINISHED、FAILED 等其他状态不会被 release() 改写。
                    self._tracker.transition(
                        request_id,
                        RequestState.CANCELLED,
                    )
            # 收尾工作 释放之后 设置 running == None
            self._running = None
            # 从tickets中移除当前ticket 但是为啥后面有个None
            # acquire成功后 当前ticket就已经从_waiting中移除了
            # 如果 ticket 存在：
            #     删除它，并返回对应的 request_id
            # 如果 ticket 不存在：
            #     不报错，返回 None
            # 如果写成 self._tickets.pop(ticket) 那么 ticket 不存在时会抛出 KeyError。就是 java集合中的if_present聚合方法 存在则执行，不存在则不执行
            self._tickets.pop(ticket, None)
            # 释放之后，需要唤醒还阻塞在_condition上的所有线程
            # 被唤醒的请求重新检查“执行槽是否空闲、队首是否是自己”
            self._condition.notify_all()

    def cancel(self, ticket):
        with self._condition:
            request_id = self._tickets.get(ticket)
            if request_id is None:
                raise KeyError("未知或已结束的 ticket")

            current = self._tracker.current_state(request_id)

            if current == RequestState.CANCELLING:
                raise RuntimeError("请求已在取消中")
            # WAITING → CANCELLED
            if current == RequestState.WAITING:
                self._tracker.transition(
                    request_id,
                    RequestState.CANCELLED,
                )
                self._waiting.remove(ticket)
                self._cancelled[ticket] = request_id
                self._tickets.pop(ticket)
            # RUNNING -> CANCELLING
            elif current == RequestState.RUNNING:
                self._tracker.transition(
                    request_id,
                    RequestState.CANCELLING,
                )
            else:
                raise RuntimeError(
                    f"当前状态不能取消: {current.value}"
                )
            # 取消依然是需要唤醒
            # 主要是为了唤醒可能阻塞在 acquire() 里的请求，让它通过 _raise_if_cancelled() 感知取消。对正在模型 Forward 的请求来说，notify_all() 不能中断模型计算，它仍要在返回后经过安全点才能退出。
            self._condition.notify_all()

    def cancel_request(self, request_id: str):
        # 为啥要提供一个通过request_id的取消呢？
        # request_id：对外暴露的请求标识，用于查询、日志和取消
        # 客户端可以从 SSE 响应头拿到：X-Request-ID
        # 主要就是为客户端提供的取消方式
        with self._condition:
            ticket = next(
                (
                    ticket
                    for ticket, current_id in self._tickets.items()
                    if current_id == request_id
                ),
                None,
            )

        if ticket is None:
            raise KeyError(f"未知或已结束的 request_id: {request_id}")

        self.cancel(ticket)

    # 增加的一个 commit 动作
    # 就是在生成结束后，也就是decode阶段结束了，do_post里面需要处理后续动作
    # 提交本轮生成的结果 begin_commit() 是获得提交资格、建立提交边界
    def begin_commit(self, ticket):
        with self._condition:
            if self._running is not ticket:
                raise RuntimeError("只能提交当前正在执行的 ticket")

            request_id = self._tickets[ticket]
            # 状态从 RUNNING -> COMMITTING
            self._tracker.transition(
                request_id,
                RequestState.COMMITTING,
            )

    # 检查当前的ticket是否已经有取消事件
    def is_cancelling(self, ticket) -> bool:
        with self._condition:
            request_id = self._tickets.get(ticket)
            if request_id is None:
                return False

            return (
                self._tracker.current_state(request_id)
                == RequestState.CANCELLING
            )

    def finish(self, ticket):
        self._complete(ticket, RequestState.FINISHED)

    def fail(self, ticket):
        self._complete(ticket, RequestState.FAILED)

    # complete分两种情况，一种是请求状态是FINISHED 另外一种是FAILED
    def _complete(self, ticket, outcome: RequestState):
        with self._condition:
            if self._running is not ticket:
                raise RuntimeError("只能结束当前正在执行的 ticket")

            request_id = self._tickets[ticket]
            # 状态流转到 outcome
            self._tracker.transition(request_id, outcome)
            # 移除当前完成的ticket
            self._tickets.pop(ticket, None)

    # 调度器内部使用，如果当前ticket在 cancelled的缓冲区中存在，则认为是当前凭证已经有取消请求
    # 这里就是响应这个取消请求。具体调用在 acquire 中 代码写的一个类似切面中
    def _raise_if_cancelled(self, ticket):
        if ticket in self._cancelled:
            request_id = self._cancelled.pop(ticket)
            raise RequestCancelledError(request_id)

    # 把内部的_tracker 提供一个get方法 是把内部对象封装成属性访问入口：
    # 调用的时候就可以不用加括号 scheduler.tracker.current_state(request_id)
    @property
    def tracker(self) -> RequestStateTracker:
        return self._tracker
