from threading import Lock, Timer

from squid_serving.scheduler.base import Scheduler

# 请求超时监视器
# 每个 request_id 对应一个独立的超时监视器。
class RequestTimeoutMonitor:
    def __init__(self, scheduler: Scheduler, request_id: str, timeout_seconds: float):
        # 当前请求监控器的超时时间
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        # 调度器
        self._scheduler = scheduler
        # 请求ID 嗯，怎么一个请求一个 RequestTimeoutMonitor 也合理，只是这里scheduler是共享的
        # 反过来理解是可以的 一个请求 到 一个调度器
        self._request_id = request_id
        # 监视器自己的锁
        self._lock = Lock()
        # 是否成功触发了超时取消，不只是时间是否到了
        self._expired = False
        # 当前监控器是否已关闭，不是直接描述请求本身是否关闭
        self._closed = False
        # 时钟函数 ？这里没看懂 _on_timeout 应该不会在这里调用，只是传递了方法
        # threading.Timer 是一个延迟执行回调的一次性定时器，本质上也是一种线程封装。
        # timeout_seconds：等待多少秒；self._on_timeout：时间到以后要调用的绑定方法。
        self._timer = Timer(timeout_seconds, self._on_timeout)
        # daemon=True 是守护线程
        # 表示 Timer 对应的是守护线程：当进程中只剩守护线程时，Python 进程可以直接退出，不必等待这些线程结束。
        self._timer.daemon = True

    # 触发器 时间到以后要调用的绑定方法
    def _on_timeout(self):
        with self._lock:
            if self._closed:
                return

            try:
                # 这里意味着当前请求创建的定时器触发后，调用调度器的cancel_request 这里只是发送cancel请求，不保证一定能取消
                self._scheduler.cancel_request(self._request_id)
            # 把超时取消失败视为一种正常竞争结果；是否还需要记录这些失效次数，可以留给后续可观测性，而不是通过 Timer 线程异常干扰请求。
            # 这一点和 Java 很像：线程有各自独立的调用栈，子线程里的异常不会自动抛回启动它的线程。
            # 所以当前 Monitor 对正常竞争产生的 KeyError / RuntimeError 自行处理；如果未来要把异常交给请求线程，就需要显式增加错误保存或通知机制。
            except (KeyError, RuntimeError):
                return
            # 更新_expired 状态为True 表示已经触发了超时取消
            # _expired=True 表示取消被接受，不一定已经取消完成
            self._expired = True

    # 启动当前的请求的定时器
    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("已关闭的超时监控器不能启动")

            self._timer.start()

    # 暴露给外部的内部属性 可以通过 requestTimeoutMonitor.expired 直接调用
    @property
    def expired(self) -> bool:
        with self._lock:
            return self._expired

    # 关闭当前的定时器
    # close() 不能强杀已经开始执行的回调
    def close(self):
        with self._lock:
            self._closed = True
            # Timer.cancel() 能阻止尚未开始的回调，但如果 _on_timeout() 已经开始，就不能直接把它杀掉。
            self._timer.cancel()
    