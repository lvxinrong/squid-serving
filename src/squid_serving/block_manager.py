from collections import deque
from threading import Lock

class BlockPoolExhausted(RuntimeError):
    pass

class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("num_blocks 必须是正整数")
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size 必须是正整数")

        # block总数量
        self.num_blocks = num_blocks
        # 每个block的大小 这里具体大小是什么含义？
        # 每个物理块最多能保存多少个 Token 的 KV
        self.block_size = block_size
        # 链表的可用块，释放，分配都会操作这个队列
        self._free_blocks = deque(range(num_blocks))
        # 所有块的引用计数
        self._ref_counts = [0] * self.num_blocks
        # _tables 决定“每条序列依次用了哪些物理块”。
        self._tables = {}
        self._lock = Lock()

    @property
    def free_block_count(self) -> int:
        with self._lock:
            return len(self._free_blocks)

    def create_sequence(self, sequence_id: str):
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("sequence_id 必须是非空字符串")

        with self._lock:
            if sequence_id in self._tables:
                raise ValueError("sequence_id 已存在")

            self._tables[sequence_id] = []


    def _table_locked(self, sequence_id: str) -> list[int]:
        try:
            return self._tables[sequence_id]
        except KeyError as error:
            raise KeyError("未知 sequence_id") from error

    # token_count 序列的总 Token 数量
    def ensure_capacity(self, sequence_id: str, token_count: int) -> tuple[int, ...]:
        if type(token_count) is not int or token_count < 0:
            raise ValueError("token_count 必须是非负整数")

        with self._lock:
            # table 保存已分配的物理块 ID；
            # len(table) 是已分配的逻辑块数量，不是 Token 数量。
            table = self._table_locked(sequence_id)
            # 容纳序列总 Token 数一共需要多少块，向上取整。
            required_blocks = (token_count + self.block_size - 1) // self.block_size
            # 总需求块数 - 已分配块数 = 还需要补分配的块数。
            additional = required_blocks - len(table)
            # 表示容量已经足够，不重复分配，也不会因为传入更小 Token 数而缩容。
            if additional <= 0:
                return ()

            # 需要分配的块数量超过总体可用的块
            if additional > len(self._free_blocks):
                raise BlockPoolExhausted(
                    f"还需要 {additional} 个块，"
                    f"当前仅剩 {len(self._free_blocks)} 个"
                )
            # 本次新增的块集合
            allocated = []
            for _ in range(additional):
                # 这里的block_id 不太理解是怎么生成的？ free_blocks是链表，取下标没有意义
                # 当前 BlockManager 物理块池里的固定编号, block_id 在这个 BlockManager 的块池内是固定且唯一的物理位置编号，但不是永久不重用、全系统唯一的身份。
                # 假设 _free_blocks 是 [0,1,2,3] 调用一次popleft()后 返回0 并删除0在_free_blocks中。变成 [1, 2, 3]。后面释放的话，也是 _free_blocks.append(block_id)
                # 变成 [1,2,3,0]
                block_id = self._free_blocks.popleft()
                # 记录当前可分配块的引用数量 = 1
                self._ref_counts[block_id] = 1
                # 已分配的物理块list.append(block_id) 等价于 self._tables[sequence_id].append(block_id)
                # table 则保存这条序列完整、按逻辑顺序排列的块号列表
                table.append(block_id)
                allocated.append(block_id)

            return  tuple(allocated)

    # 返回序列已分配的block元组
    def block_table(self, sequence_id: str) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._table_locked(sequence_id))

    # 这条序列当前已分配的所有物理块，总共最多能容纳多少个 Token。
    def token_capacity(self, sequence_id: str) -> int:
        with self._lock:
            return (
                len(self._table_locked(sequence_id))
                * self.block_size
            )

    # 声明还有一个使用者需要这块 KV，因此它的生命周期引用计数要加一。
    # 以后做 Prefix Sharing，A、B 可能拥有相同前缀，因此可以共享同一个物理块：
    def retain_block(self, block_id: int):
        self._validate_block_id(block_id)
        with self._lock:
            if self._ref_counts[block_id] < 1:
                raise RuntimeError("不能引用已释放的块")
            self._ref_counts[block_id] += 1

    # 释放的是一个引用
    def release_block(self, block_id: int) -> bool:
        self._validate_block_id(block_id)
        with self._lock:
            if any(
                    block_id in table
                    for table in self._tables.values()
            ):
                raise RuntimeError(
                    "块仍被 BlockTable 引用，"
                    "必须使用 release_sequence"
                )
            return self._release_block_locked(block_id)

    # 释放序列 和 序列已经占有的block
    def release_sequence(self, sequence_id: str) -> tuple[int, ...]:
        with self._lock:
            table = self._tables.pop(sequence_id, None)
            if table is None:
                return ()

            freed = []
            for block_id in table:
                if self._release_block_locked(block_id):
                    freed.append(block_id)

            return tuple(freed)

    # block的引用次数
    def ref_count(self, block_id: int) -> int:
        self._validate_block_id(block_id)
        with self._lock:
            return self._ref_counts[block_id]

    # 物理块block的释放内部方法
    def _release_block_locked(self, block_id: int) -> bool:
        if self._ref_counts[block_id] < 1:
            raise RuntimeError("物理块不能重复释放")

        self._ref_counts[block_id] -= 1

        if self._ref_counts[block_id] > 0:
            return False

        self._free_blocks.append(block_id)
        return True

    def _validate_block_id(self, block_id: int):
        if (
            type(block_id) is not int
            or not 0 <= block_id < self.num_blocks
        ):
            raise ValueError("非法 block_id")