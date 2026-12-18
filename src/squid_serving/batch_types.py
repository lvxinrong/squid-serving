from dataclasses import dataclass


@dataclass(frozen=True)
class BatchRequestContext:
    # 这是哪个请求？用于取消、日志和状态跟踪
    request_id: str
    # 这份 KV 属于谁？用于缓存读取、提交和 TTL
    session_id: str
    # 它最初位于 Batch 的哪个位置？用于结果归位
    original_index: int
    # 本次要计算什么？
    input_ids: list[int]