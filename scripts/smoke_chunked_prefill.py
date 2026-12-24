import torch

from smoke_continuous_worker import (
    MODEL_DIR,
    CountingModel,
    compare_past,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.batch_step import (
    finalize_batch_step,
    start_batch_step,
    start_chunked_batch_step,
)
from squid_serving.batch_types import BatchRequestContext


def main():
    device = torch.device("cpu")
    model = CountingModel(
        load_qwen3_dir(
            MODEL_DIR,
            context_size=256,
            device=device,
        ).eval()
    )

    context = BatchRequestContext(
        request_id="chunked-request",
        session_id="chunked-session",
        original_index=0,
        input_ids=[13, 14, 15, 16, 17],
    )
    input_ids = torch.tensor(
        [[13, 14, 15, 16, 17]],
        dtype=torch.long,
        device=device,
    )

    model.calls = 0
    full_state = start_batch_step(
        model,
        [context],
        input_ids,
    )
    full_calls = model.calls
    finalize_batch_step(full_state)

    model.calls = 0
    chunked_state = start_chunked_batch_step(
        model,
        context,
        input_ids,
        chunk_size=2,
    )
    chunked_calls = model.calls
    finalize_batch_step(chunked_state)

    full_result = full_state.results[0]
    chunked_result = chunked_state.results[0]

    assert full_calls == 1
    assert chunked_calls == 3

    assert chunked_result.generated_token_ids == (
        full_result.generated_token_ids
    )
    assert chunked_result.num_computed_tokens == 5
    assert full_result.num_computed_tokens == 5
    assert chunked_state.position_offsets == [5]
    assert chunked_state.history_mask.tolist() == [
        [True, True, True, True, True]
    ]

    max_kv_diff = compare_past(
        chunked_state.past_kv,
        full_state.past_kv,
        0,
    )

    print(f"full_generated={full_result.generated_token_ids}")
    print(
        f"chunked_generated={chunked_result.generated_token_ids}"
    )
    print(f"full_calls={full_calls}")
    print(f"chunked_calls={chunked_calls}")
    print(f"max_kv_diff={max_kv_diff}")
    print("Real Qwen chunked prefill matches full prefill")


if __name__ == "__main__":
    main()
