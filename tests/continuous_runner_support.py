import torch
from squid_serving.batch_types import BatchRequestContext
from squid_serving.scheduler.continuous import ContinuousRequestSpec
from squid_serving.scheduler.continuous_runner import ContinuousExecutionRequest


class ContinuousFakeModel:
    def __init__(self):
        self.calls = 0

    def __call__(
        self,
        input_ids,
        past_kv=None,
        use_cache=False,
        position_offset=0,
        position_offsets=None,
        history_mask=None,
    ):
        assert use_cache is True

        self.calls += 1
        batch_size, input_length = input_ids.shape
        past_length = (
            past_kv[0][0].shape[2]
            if past_kv is not None
            else 0
        )

        if history_mask is not None:
            assert history_mask.shape == (
                batch_size,
                past_length,
            )

        computed = (
            past_length + input_length
            if past_kv is not None
            else input_length
        )

        logits = torch.zeros(batch_size, 1, 16)
        for row in range(batch_size):
            next_id = (input_ids[row, -1].item() + 1) % 16
            logits[row, 0, next_id] = 1.0

        key = torch.full(
            (batch_size, 1, computed, 1),
            float(computed),
        )
        value = torch.full(
            (batch_size, 1, computed, 1),
            float(computed + 1),
        )
        return logits, [(key, value)]


def make_request(request_id, original_index, arrival, tokens, input_ids):
    return ContinuousExecutionRequest(
        spec=ContinuousRequestSpec(
            request_id=request_id,
            arrival_step=arrival,
            num_tokens=tokens,
        ),
        context=BatchRequestContext(
            request_id=request_id,
            session_id=f"session-{request_id}",
            original_index=original_index,
            input_ids=input_ids,
        ),
    )
