import torch
import pytest
from squid_serving.cache import (
    SessionCacheEntry,
    resolve_cache_reuse,
)

from squid_serving.runtime import run_generation, stream_generation


class FakeModel:
    def __init__(self, next_token_ids):
        self.next_token_ids = next_token_ids
        self.forward_inputs = []

    def __call__(
        self,
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offset=0,
    ):
        assert use_cache is True

        expected_past = (
            None if position_offset == 0 else position_offset
        )
        assert past_kv == expected_past

        self.forward_inputs.append(input_ids[0].tolist())

        if not hasattr(self, "forward_offsets"):
            self.forward_offsets = []
        self.forward_offsets.append(position_offset)

        computed = position_offset + input_ids.shape[1]

        logits = torch.zeros(1, 1, 16)
        next_token_id = self.next_token_ids[
            len(self.forward_inputs) - 1
        ]
        logits[0, 0, next_token_id] = 1.0

        return logits, computed



def test_first_token_eos_has_no_decode():
    model = FakeModel([15])

    result = run_generation(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=8,
        eos_id=15,
    )

    assert result.prompt_token_ids == [1, 2, 3]
    assert result.generated_token_ids == [15]
    assert result.finish_reason == "eos"
    assert result.num_computed_tokens == 3
    assert result.past_kv == 3
    assert model.forward_inputs == [[1, 2, 3]]


def test_length_one_does_not_run_extra_decode():
    model = FakeModel([4])

    result = run_generation(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=1,
        eos_id=15,
    )

    assert result.generated_token_ids == [4]
    assert result.finish_reason == "length"
    assert result.num_computed_tokens == 3
    assert result.past_kv == 3
    assert model.forward_inputs == [[1, 2, 3]]


def test_decode_stops_without_extra_forward():
    model = FakeModel([4, 5, 6])

    result = run_generation(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=3,
        eos_id=15,
    )

    assert result.generated_token_ids == [4, 5, 6]
    assert result.finish_reason == "length"
    assert result.num_computed_tokens == 5
    assert result.past_kv == 5
    assert model.forward_inputs == [
        [1, 2, 3],
        [4],
        [5],
    ]

def test_stream_yields_tokens_and_returns_result():
    model = FakeModel([4, 5])
    stream = stream_generation(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=2,
        eos_id=15,
    )

    assert next(stream) == 4
    assert next(stream) == 5

    with pytest.raises(StopIteration) as stopped:
        next(stream)

    result = stopped.value.value

    assert result.generated_token_ids == [4, 5]
    assert result.num_computed_tokens == 4
    assert result.past_kv == 4
    assert result.finish_reason == "length"

def test_input_ids_must_be_tensor():
    with pytest.raises(TypeError, match="torch.Tensor"):
        run_generation(
            FakeModel([4]),
            {"input_ids": [[1, 2, 3]]},
            max_new_tokens=1,
            eos_id=15,
        )


def test_reused_prefix_only_computes_delta():
    model = FakeModel([4, 5])

    result = run_generation(
        model,
        torch.tensor([[7, 8]]),
        max_new_tokens=2,
        eos_id=15,
        past_kv=3,
        position_offset=3,
    )

    assert result.prompt_token_ids == [7, 8]
    assert result.generated_token_ids == [4, 5]

    # 已有 3 + 本轮输入 2 + 第一次 Decode 输入 1
    assert result.num_computed_tokens == 6
    assert result.past_kv == 6

    assert model.forward_inputs == [
        [7, 8],
        [4],
    ]
    assert model.forward_offsets == [3, 5]


def test_offset_without_cache_is_rejected():
    with pytest.raises(ValueError, match="position_offset"):
        run_generation(
            FakeModel([4]),
            torch.tensor([[1, 2, 3]]),
            max_new_tokens=1,
            eos_id=15,
            position_offset=3,
        )

def test_prefix_mismatch_fallback_matches_full_recompute():
    entry = SessionCacheEntry(
        token_ids=(1, 2, 3, 4),
        past_kv=3,
        cached_token_count=3,
    )
    full_input_ids = [1, 2, 9, 4]

    reuse = resolve_cache_reuse(
        entry,
        full_input_ids,
    )

    # 中间 Token 从 3 变成 9，旧 KV 整段失效。
    assert reuse.input_ids == full_input_ids
    assert reuse.past_kv is None
    assert reuse.position_offset == 0
    assert reuse.reused_token_count == 0

    fallback_model = FakeModel([4, 5])
    fallback_result = run_generation(
        fallback_model,
        torch.tensor([reuse.input_ids]),
        max_new_tokens=2,
        eos_id=15,
        past_kv=reuse.past_kv,
        position_offset=reuse.position_offset,
    )

    baseline_model = FakeModel([4, 5])
    baseline_result = run_generation(
        baseline_model,
        torch.tensor([full_input_ids]),
        max_new_tokens=2,
        eos_id=15,
    )

    assert fallback_result.generated_token_ids == (
        baseline_result.generated_token_ids
    )
    assert fallback_result.num_computed_tokens == (
        baseline_result.num_computed_tokens
    )
    assert fallback_result.past_kv == baseline_result.past_kv

    # 两条路径都从完整新序列开始，没有携带旧位置或旧 KV。
    assert fallback_model.forward_inputs == (
        baseline_model.forward_inputs
    )
    assert fallback_model.forward_offsets == (
        baseline_model.forward_offsets
    )

