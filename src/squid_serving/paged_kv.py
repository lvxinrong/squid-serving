from threading import RLock
import torch

from squid_serving.block_manager import (
    BlockManager,
    BlockPoolExhausted,
)


class PagedKVStore:
    def __init__(self, manager: BlockManager):
        # 物理块的管理实例
        self.manager = manager
        # 感觉像是block_id 和 past_kv 的集合
        # block_id → 这个物理块实际保存的各层 K/V 张量。
        # 结构类似
        # self._storage = {
        #     block_id: [
        #         (
        #             第 0 层的 Key 块张量,
        #             第 0 层的 Value 块张量,
        #         ),
        #         (
        #             第 1 层的 Key 块张量,
        #             第 1 层的 Value 块张量,
        #         ),
        #         ...
        #     ]
        # }
        # _storage[0]：物理块 0 的各层 K/V
        # _storage[2]：物理块 2 的各层 K/V
        self._storage = {}
        # sequence_id → 该序列真实有效的 KV Token 数
        self._lengths = {}
        self._lock = RLock()


    # 初始化sequence_id, 注册一条空的逻辑 KV 序列
    def create_sequence(self, sequence_id: str):
        with self._lock:
            # 创建空 BlockTable，此时尚不分配物理块。
            self.manager.create_sequence(sequence_id)
            # 当前序列真实有效的 KV Token 数为 0。
            self._lengths[sequence_id] = 0

    # past_kv 写入到 序列中
    def write_sequence(self, sequence_id: str, past_kv):
        # 检查past_kv 形状是否合法，并获取past_kv中所有token的数量
        token_count = self._validate_past_kv(past_kv)

        with self._lock:
            # new_blocks 是 manager根据总的token_count 和 当前sequence已经分配的物理块计算并且分配的新的block集合
            new_blocks = self.manager.ensure_capacity(
                sequence_id,
                token_count,
            )
            # 为刚刚分配到块号的物理块，真正创建用于保存 K/V 的张量空间
            # past_kv的key的形状是 (b, n_kv_heads, num_tokens, head_dim)
            # 每个张量的形状是 shape = (1, key.shape[1], block_size, key.shape[3]) -> (1, n_kv_heads, block_size, head_dim)
            # 其实这个形状就是 past_kv的标准形状，只是num_tokens维度换成了固定了block_size 也就是每个block可以存放的token数量
            self._ensure_storage(new_blocks, past_kv)
            # table -> 序列已分配的block元组
            table = self.manager.block_table(sequence_id)
            # 准确说是 block_save_token_size
            block_size = self.manager.block_size

            with torch.no_grad():
                # logical_index block列表的下标，block_id 具体的block_id
                for logical_index, block_id in enumerate(table):
                    # 开始位置 = block的位置 * 每个block可以存储的token数量
                    # 也就是说 start 就是某个block的token的起始位置
                    start = logical_index * block_size
                    # 如果当前块的起始位置 超过了past_kv中的token数量，跳出循环。
                    # 防止把多分配的块或尾块空槽位误认为有效 Token
                    if start >= token_count:
                        break
                    # 结束位置 应该是为了处理最后一个块放不满的时候，取start + block_size和token_count的最小值
                    end = min(
                        start + block_size,
                        token_count,
                    )
                    # 这里是什么意思，按照我的理解，这个应该是本块要存放的token数量了？
                    # 当前这个物理块实际需要写入多少个 Token
                    valid = end - start
                    # 遍历past_kv 中每一层layer的k和v
                    for layer_index, (key, value) in enumerate(past_kv):
                        # 获取已经存放在block_id中k和v
                        block_key, block_value = self._storage[
                            block_id
                        ][layer_index]
                        # 这里没理解，如果我可能会是 torch.cat(block_key, key, dim = 2)
                        # 这里使用 copy_()，是因为物理块在 _ensure_storage() 中已经创建成了固定大小的张量。现在要做的是把数据填进已有槽位，而不是改变张量形状。
                        # start-end 就是需要放入到本块中的token。 :valid 应该是要复制到block_key张量中的位置
                        # valid 是本块有效 Token 的数量，valid 表示这块写几个 Token；块内槽位范围是 0～valid-1，最多写满 block_size 个槽位。
                        block_key[:, :, :valid, :].copy_(
                            key[:, :, start:end, :]
                        )
                        block_value[:, :, :valid, :].copy_(
                            value[:, :, start:end, :]
                        )

            self._lengths[sequence_id] = token_count



    def write_batch(self, items):
        if not items:
            raise ValueError("批量写入不能为空")

        prepared = [
            (
                sequence_id,
                past_kv,
                self._validate_past_kv(past_kv),
            )
            for sequence_id, past_kv in items
        ]

        sequence_ids = [
            item[0]
            for item in prepared
        ]
        if len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("sequence_id 不能重复")

        with self._lock:
            if any(
                sequence_id in self._lengths
                for sequence_id in sequence_ids
            ):
                raise ValueError("批量写入的序列不能已存在")

            required_blocks = sum(
                (
                    token_count
                    + self.manager.block_size
                    - 1
                )
                // self.manager.block_size
                for _, _, token_count in prepared
            )
            available = self.manager.free_block_count

            if required_blocks > available:
                raise BlockPoolExhausted(
                    f"批量写入需要 {required_blocks} 个块，"
                    f"当前仅剩 {available} 个"
                )

            created = []

            try:
                for sequence_id, past_kv, _ in prepared:
                    self.create_sequence(sequence_id)
                    created.append(sequence_id)
                    self.write_sequence(
                        sequence_id,
                        past_kv,
                    )
            except Exception:
                for sequence_id in reversed(created):
                    self.release_sequence(sequence_id)
                raise


    def append_sequence(
        self,
        sequence_id: str,
        new_past_kv,
    ):
        token_count = self._validate_past_kv(new_past_kv)

        with self._lock:
            old_length = self._lengths[sequence_id]

            if old_length > 0:
                old_table = self.manager.block_table(sequence_id)
                old_layers = self._storage[old_table[0]]

                if len(old_layers) != len(new_past_kv):
                    raise ValueError("新增 KV 层数必须与已有 KV 一致")

                for (old_key, _), (key, _) in zip(old_layers, new_past_kv,):
                    old_head_shape = (old_key.shape[1], old_key.shape[3],)
                    new_head_shape = (key.shape[1], key.shape[3],)
                    if old_head_shape != new_head_shape:
                        raise ValueError("新增 KV 头部形状必须与已有 KV 一致")

            new_length = old_length + token_count
            new_blocks = self.manager.ensure_capacity(sequence_id, new_length,)
            self._ensure_storage(new_blocks, new_past_kv,)

            table = self.manager.block_table(sequence_id)
            block_size = self.manager.block_size

            with torch.no_grad():
                for logical_index, block_id in enumerate(table):
                    block_start = logical_index * block_size
                    block_end = block_start + block_size

                    start = max(old_length, block_start,)
                    end = min(new_length, block_end,)

                    if start >= end:
                        continue

                    source_start = start - old_length
                    source_end = end - old_length
                    target_start = start - block_start
                    target_end = end - block_start

                    for layer_index, (key, value,) in enumerate(new_past_kv):
                        block_key, block_value = self._storage[block_id][layer_index]

                        block_key[:,:,target_start:target_end,:,].copy_(
                            key[:,:,source_start:source_end,:,]
                        )
                        block_value[:,:,target_start:target_end,:,].copy_(
                            value[:,:,source_start:source_end,:,]
                        )
            self._lengths[sequence_id] = new_length


    def append_full_sequence(
        self,
        sequence_id: str,
        past_kv,
    ):
        full_length = self._validate_past_kv(past_kv)

        with self._lock:
            old_length = self._lengths[sequence_id]

            if full_length < old_length:
                raise ValueError(
                    "完整 KV 长度不能小于已保存长度"
                )
            if full_length == old_length:
                raise ValueError("没有新增 KV Token")

            new_past_kv = [
                (
                    key[:, :, old_length:, :],
                    value[:, :, old_length:, :],
                )
                for key, value in past_kv
            ]

            self.append_sequence(
                sequence_id,
                new_past_kv,
            )

    def append_full_batch(self, items):
        if not items:
            raise ValueError("批量 Append 不能为空")

        prepared = [
            (
                sequence_id,
                past_kv,
                self._validate_past_kv(past_kv),
            )
            for sequence_id, past_kv in items
        ]

        sequence_ids = [
            item[0]
            for item in prepared
        ]
        if len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("sequence_id 不能重复")

        with self._lock:
            additional_blocks = 0

            for (
                sequence_id,
                past_kv,
                full_length,
            ) in prepared:
                old_length = self._lengths[sequence_id]

                if full_length <= old_length:
                    raise ValueError(
                        "批量 Append 的每条序列都必须增长"
                    )

                new_past_kv = [
                    (
                        key[:, :, old_length:, :],
                        value[:, :, old_length:, :],
                    )
                    for key, value in past_kv
                ]

                if old_length > 0:
                    old_table = self.manager.block_table(
                        sequence_id
                    )
                    old_layers = self._storage[old_table[0]]

                    if len(old_layers) != len(new_past_kv):
                        raise ValueError(
                            "新增 KV 层数必须与已有 KV 一致"
                        )

                    for (old_key, _), (key, _) in zip(
                        old_layers,
                        new_past_kv,
                    ):
                        old_shape = (
                            old_key.shape[1],
                            old_key.shape[3],
                        )
                        new_shape = (
                            key.shape[1],
                            key.shape[3],
                        )
                        if old_shape != new_shape:
                            raise ValueError(
                                "新增 KV 头部形状必须一致"
                            )

                table = self.manager.block_table(
                    sequence_id
                )
                required_blocks = (
                    full_length
                    + self.manager.block_size
                    - 1
                ) // self.manager.block_size

                additional_blocks += max(
                    0,
                    required_blocks - len(table),
                )

            available = self.manager.free_block_count
            if additional_blocks > available:
                raise BlockPoolExhausted(
                    f"批量 Append 还需要 {additional_blocks} 个块，"
                    f"当前仅剩 {available} 个"
                )

            for sequence_id, past_kv, _ in prepared:
                self.append_full_sequence(
                    sequence_id,
                    past_kv,
                )



    # 读取sequence存储的kv
    def read_sequence(self, sequence_id: str):
        with self._lock:
            length = self._lengths[sequence_id]
            if length == 0:
                raise ValueError("序列还没有 KV")

            table = self.manager.block_table(sequence_id)
            block_size = self.manager.block_size
            layer_count = len(self._storage[table[0]])
            result = []

            for layer_index in range(layer_count):
                keys = []
                values = []

                for logical_index, block_id in enumerate(table):
                    start = logical_index * block_size
                    if start >= length:
                        break

                    valid = min(
                        block_size,
                        length - start,
                    )
                    # layer_index是内层循环中是固定的值，这里意思就是获取所有已分配给当前sequence的block中某个层的k v
                    block_key, block_value = self._storage[
                        block_id
                    ][layer_index]
                    # 所有block取出来的kv 组合成当前层的(past_k, past_v)
                    keys.append(
                        block_key[:, :, :valid, :]
                    )
                    values.append(
                        block_value[:, :, :valid, :]
                    )
                # 这里其实就是在组装 (B, n_kv_head, num_tokens, head_dim)
                # 也就是说，这里在复原整个past_kv
                result.append((
                    torch.cat(keys, dim=2),
                    torch.cat(values, dim=2),
                ))
            # 返回的就是标准的past_kv (B, n_kv_heads, num_tokens, head_dim)
            return result

    # 返回的是该序列已经写入的有效 KV Token 数量
    def valid_token_count(self, sequence_id: str) -> int:
        with self._lock:
            return self._lengths[sequence_id]

    # 查询当前序列中的内部可用空间，就是已分配的块 * 每个块可以存储的token数量 - 实际存储的token数量
    def internal_fragmentation(self, sequence_id: str) -> int:
        with self._lock:
            return (
                self.manager.token_capacity(sequence_id)
                - self._lengths[sequence_id]
            )

    # 释放sequence
    # 释放这条序列对物理块的持有关系，并删除序列级长度记录；只有不再被任何人引用的块，才删除真实 KV 存储。
    def release_sequence(
        self,
        sequence_id: str,
    ) -> tuple[int, ...]:
        with self._lock:
            # 已经释放的block_id集合，这里需要记一下，freed里面的block有个前提条件，就是ref == 0 才能算freed
            freed = self.manager.release_sequence(sequence_id)
            # 释放记录的sequence已经存放的真实token数量记录
            self._lengths.pop(sequence_id, None)

            for block_id in freed:
                # 释放storage中真实存放的past_kv
                self._storage.pop(block_id, None)

            return freed

    # 初始化block的内部张量
    def _ensure_storage(self, block_ids, past_kv):
        block_size = self.manager.block_size

        for block_id in block_ids:
            layers = []
            for key, value in past_kv:
                # shape.shape (1, n_kv_heads, block_size, head_dim)
                shape = (
                    1,
                    key.shape[1],
                    block_size,
                    key.shape[3],
                )
                layers.append((
                    # 创建空张量, 这种空张量，能不能只保持形状，具体写入的时候，再分配空间啊。
                    # 柜子已经造好了，每个格子也都清空并贴上了默认值 0。
                    # key.new_zeros 会自动继承 dtype, device
                    # key.new_zeros(shape) 不会复用 key 的数据，也不会使用 key 原来的形状。它只是借用 key 的元信息，并按照传入的新 shape 创建一份独立的全零张量。
                    key.new_zeros(shape),
                    value.new_zeros(shape),
                ))
            self._storage[block_id] = layers

    # 以第 0 层 Key 为基准，确认整份 past_kv 符合当前 PagedKVStore 支持的结构，并取出序列总 Token 数。
    def _validate_past_kv(self, past_kv) -> int:
        if not past_kv:
            raise ValueError("past_kv 不能为空")

        first_key = past_kv[0][0]
        if first_key.ndim != 4 or first_key.shape[0] != 1:
            raise ValueError("当前仅支持 B=1 的标准 KV")

        token_count = first_key.shape[2]
        if token_count < 1:
            raise ValueError("KV Token 数必须大于 0")

        for key, value in past_kv:
            if key.shape != first_key.shape:
                raise ValueError("各层 Key 形状必须一致")
            if value.shape != key.shape:
                raise ValueError("Key / Value 形状必须一致")

        return token_count
