from dataclasses import dataclass

# continuous.py：调度逻辑与轨迹，容易单独验证
# continuous_runner.py：把调度逻辑落到真实模型执行和结果保存

# 一个请求怎样参与实验
# 告诉 Scheduler“有哪些请求、什么时候来、各自要生成多少”
@dataclass(frozen=True)
class ContinuousRequestSpec:
    # 这是哪个请求
    request_id: str
    # 它在哪个调度步到达
    arrival_step: int
    # 总共要生成多少个token
    num_tokens: int

# 某个调度步发生了什么
# Scheduler 运行后，记录“每一步实际让哪些请求做了什么”
# step 是一次 Scheduler 运行内，所有请求共享的调度时间轴
# 调度事件记录，针对调度器而言，不是请求维度。
@dataclass(frozen=True)
class ContinuousScheduleEvent:
    # 第几个调度步
    step: int
    # 发生了什么动作 prefill / decode / finish
    action: str
    # 哪些请求参与了这件事
    request_ids: tuple[str, ...]
    input_tokens: int = 0


class ContinuousBatchScheduler:
    def __init__(self, requests: list[ContinuousRequestSpec], max_batch_size: int = 3):
        if max_batch_size < 1:
            raise ValueError("max_batch_size 必须大于 0")
        # 排序是为了让 run() 能简单地按照时间顺序处理请求。
        # Python 的 sorted() 是稳定排序：如果多个请求的 arrival_step 相同，会保留它们原来的先后顺序。
        # 保证 pending 按到达时间排列，让“只检查队首”的调度逻辑成立，同时让同一步到达的请求保持 FIFO 顺序。
        self.requests: list[ContinuousRequestSpec] = sorted(
            requests,
            key=lambda request: request.arrival_step,
        )
        self.max_batch_size = max_batch_size

        request_ids = [
            request.request_id
            for request in self.requests
        ]
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("request_id 不能重复")
        if any(
            request.arrival_step < 0
            or request.num_tokens < 1
            for request in self.requests
        ):
            raise ValueError("请求到达时间与 Token 数必须有效")

    def run(self) -> tuple[ContinuousScheduleEvent, ...]:
        # 还没有到达当前 step、尚未被 Scheduler 取出的请求。
        # pending 初始就是排序后的请求列表副本
        pending = list(self.requests)
        # 已经到达，等待 Scheduler 分配 Batch 位置
        waiting = []
        # active 表示当前已经加入 Batch、正在执行的请求
        active = {}
        # ContinuousScheduleEvent 事件集合
        events = []
        # 初始化的step = 0
        step = 0

        # len(pending) != 0 or len(waiting) != 0 or len(active) != 0
        # 只要还有未到请求、等待请求或执行中请求中的任意一类，调度就继续。
        while len(pending) > 0 or len(waiting) > 0 or len(active) > 0:
            # pending 有值 且 pending中 arrival_step 最小的请求 <= 当前调度器的全局step
            # 加入到waiting队列, arrival_step > step 的请求依然保留在padding中，等待下一次循环开始
            # 把所有已经到达当前 step 的请求，从 pending 移到 waiting。
            while pending and pending[0].arrival_step <= step:
                waiting.append(pending.pop(0))

            # 当前没有活跃 Batch，但已经有请求到达并在等待，因此启动一个新的 Batch。
            if not active and waiting:
                # 从 waiting队列中取出最多self.max_batch_size个请求
                # 一次取出前 N 个请求 → 放入 admitted → 从 waiting 中批量移除
                admitted = waiting[:self.max_batch_size]
                # del 是 Python 的删除语句，这里用于删除列表中的一段元素。类似waiting 批量出队了
                del waiting[:len(admitted)]

                # active 记录入队请求，并记录每个请求剩余需要生成的token数量
                # active 的插入顺序也保留了 admitted 的顺序
                for request in admitted:
                    active[request.request_id] = (
                        # 实验中 num_tokens 是预设的实际长度；真实 Serving 中应以 max_new_tokens 作为上限，并允许 EOS 提前结束。
                        request.num_tokens
                    )
                # 创建执行事件
                # 对于新入队的请求，第一次调用模型就是prefill
                events.append(ContinuousScheduleEvent(
                    # step：Prefill 发生在哪个调度步
                    step=step,
                    # action="prefill"：动作类型
                    action="prefill",
                    # request_ids：哪些请求参与了这次 Prefill
                    request_ids=tuple(
                        request.request_id
                        for request in admitted
                    ),
                ))
            # 当前已经有活跃请求 前面判断“是否从空闲状态启动新 Batch”；这里判断“是否已有 Batch 需要继续运行”。
            elif active:
                # waiting 队列有值，且当前活跃请求数量 小于 最大请求并发处理数量
                # 只要还有请求在等待，并且当前 Batch 还有空位，就继续准入。
                while waiting and len(active) < self.max_batch_size:
                    request = waiting.pop(0)
                    active[request.request_id] = (
                        request.num_tokens
                    )
                    # 记录新进入active队列的请求，action依然是prefill
                    # 记录的是运行途中单独加入的新请求
                    events.append(ContinuousScheduleEvent(
                        step=step,
                        action="prefill",
                        request_ids=(request.request_id,),
                    ))

            # len(active) > 0
            if active:
                request_ids = tuple(active)
                # 记录 decode阶段的请求
                events.append(ContinuousScheduleEvent(
                    step=step,
                    action="decode",
                    request_ids=request_ids,
                ))
                # 本步刚完成的请求列表
                finished = []
                for request_id in request_ids:
                    # 这个请求刚刚完成了一次 Decode，剩余待生成 Token 数减 1。
                    active[request_id] -= 1
                    #等价于测试预设的 num_tokens 已全部生成。
                    if active[request_id] == 0:
                        finished.append(request_id)
                # len(finished) > 0
                if finished:
                    # 记录 finish 的请求和结束时候的step
                    # 记录哪些请求在本步结束
                    events.append(ContinuousScheduleEvent(
                        step=step,
                        action="finish",
                        request_ids=tuple(finished),
                    ))
                    # 并处理active中已经完成了finish的请求出队
                    # 将完成请求移出活跃 Batch
                    for request_id in finished:
                        active.pop(request_id)
            # step继续 + 1
            step += 1
        # 返回整个events列表
        return tuple(events)
