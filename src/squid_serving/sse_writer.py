from threading import Thread

from squid_serving.stream_buffer import QueueClosedError

# 使用缓冲区的流式写入类
class SSEWriter:
    def __init__(self, buffer, write, abort=None, on_error=None,):
        # 缓冲区
        # buffer：当前请求独立的 StreamEventBuffer；
        self.buffer = buffer
        # 写入方法？
        # 这是真正执行单条事件写入的函数。在 HTTP 中传入的是：
        # self._write_sse 实际上执行
        # self.wfile.write(event)
        # self.wfile.flush()
        self.write = write
        # 中止清理回调
        # http传入的是 self._abort_connection 用于在无法正常关闭时：
        # shutdown socket -> close connection -> 尝试唤醒阻塞中的网络写入
        # 它只会在 abort() 时被调用，正常的 close() 不会走到这条强制中止路径。
        self.abort_callback = abort
        self.on_error = on_error
        # 错误集合 保存后台 Writer 线程捕获的异常，供生产者线程后续读取；
        self.errors = []
        # 执行线程
        self.thread = Thread(target=self._run, daemon=True)

    # 启动SSEWrite的内部异步线程
    def start(self):
        self.thread.start()
    # 提交 SSEWriter event
    def emit(self, event, timeout=None):
        # 先看保存后台 Writer 线程捕获的异常 如果有就抛出去
        if self.errors:
            raise self.errors[0]
        # event进入buffer
        self.buffer.put(event, timeout=timeout)

    # 关闭buffer
    def close(self):
        self.buffer.close()

    # 协同等待？但具体怎么用呢
    # 看到了，再http do post 最后的finally中执行
    # 等待后台线程结束 当前请求线程最多等待 1 秒，让 SSEWriter 把剩余事件写完并退出。
    def join(self, timeout=None):
        self.thread.join(timeout=timeout)

    # 也是请求维度，如果发生异常的情况下，执行abort
    # 它不只用于异常分支，也用于正常 close + join 后，Writer 仍无法退出的兜底清理。也就是：
    # 先尝试优雅关闭
    # → 等一秒仍未退出
    # → abort()，关闭 Buffer 并中止连接
    def abort(self):
        # 关闭buffer
        self.buffer.close()
        # 执行http的 self._abort_connection 用于在无法正常关闭时：
        if self.abort_callback is not None:
            self.abort_callback()

    # 内部方法，其实就是java中的Thread的 Runnable接口吧
    # _run()的循环是:
    # 从 buffer 取出一条事件
    # → 调用注入的 write(event)
    # → 再取下一条
    def _run(self):
        try:
            while True:
                event = self.buffer.get()
                self.write(event)
        # 退出分两类：
        # QueueClosedError：
        # 队列已关闭且已排空，属于正常结束，return
        except QueueClosedError:
            return
        # 其他 Exception：
        # 保存到 self.errors
        # 关闭 buffer，通知生产者输出链路已经异常
        except Exception as error:
            self.errors.append(error)
            try:
                if self.on_error is not None:
                    self.on_error(error)
            finally:
                self.buffer.close()

