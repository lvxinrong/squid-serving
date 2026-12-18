from pathlib import Path

import torch
from transformers import AutoTokenizer

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.batch_runtime import run_static_batch
from squid_serving.runtime import run_generation

SERVING_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = (
    SERVING_ROOT.parent
    / "squid-llms"
    / "data/model_pth/qwen3/qwen3-0_6b"
)

class ScheduledEosModel:
    def __init__(self, model, eos_id, schedule):
        self.model = model
        self.eos_id = eos_id
        self.schedule = schedule
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        logits, past_kv = self.model(*args, **kwargs)
        logits = logits.clone()

        for row, action in self.schedule.get(
            self.calls,
            {},
        ).items():
            if action == "eos":
                logits[row, -1, self.eos_id] = 1e9
            elif action == "suppress":
                logits[row, -1, self.eos_id] = -1e9
            else:
                raise ValueError(f"未知 EOS 动作: {action}")

        return logits, past_kv

def compare_request(name, batch_request, serial_result):
    assert (
        batch_request.generated_token_ids
        == serial_result.generated_token_ids
    )
    assert batch_request.finish_reason == (
        serial_result.finish_reason
    )
    assert batch_request.num_computed_tokens == (
        serial_result.num_computed_tokens
    )

    max_diff = 0.0

    for batch_layer, serial_layer in zip(
        batch_request.past_kv,
        serial_result.past_kv,
    ):
        for batch_tensor, serial_tensor in zip(
            batch_layer,
            serial_layer,
        ):
            assert batch_tensor.shape == serial_tensor.shape

            torch.testing.assert_close(
                batch_tensor,
                serial_tensor,
                rtol=1e-4,
                atol=1e-4,
            )
            max_diff = max(
                max_diff,
                (batch_tensor - serial_tensor)
                .abs()
                .max()
                .item(),
            )

    print(f"{name}_generated={batch_request.generated_token_ids}")
    print(f"{name}_finish_reason={batch_request.finish_reason}")
    print(
        f"{name}_num_computed_tokens="
        f"{batch_request.num_computed_tokens}"
    )
    print(f"{name}_max_kv_diff={max_diff}")


def main():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    eos_id = tokenizer.eos_token_id
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()

    input_a = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
        device=device,
    )
    input_b = torch.tensor(
        [[5, 6, 7, 8]],
        dtype=torch.long,
        device=device,
    )
    max_new_tokens = 4

    model_a = ScheduledEosModel(
        model,
        eos_id,
        schedule={
            1: {0: "eos"},
        },
    )
    serial_a = run_generation(
        model_a,
        input_a,
        max_new_tokens=max_new_tokens,
        eos_id=eos_id,
    )

    model_b = ScheduledEosModel(
        model,
        eos_id,
        schedule={
            1: {0: "suppress"},
            2: {0: "suppress"},
            3: {0: "eos"},
        },
    )
    serial_b = run_generation(
        model_b,
        input_b,
        max_new_tokens=max_new_tokens,
        eos_id=eos_id,
    )

    batch_model = ScheduledEosModel(
        model,
        eos_id,
        schedule={
            1: {
                0: "eos",
                1: "suppress",
            },
            2: {0: "suppress"},
            3: {0: "eos"},
        },
    )
    batch_result = run_static_batch(
        batch_model,
        torch.cat([input_a, input_b], dim=0),
        max_new_tokens=max_new_tokens,
        eos_id=eos_id,
    )

    assert serial_a.finish_reason == "eos"
    assert len(serial_a.generated_token_ids) == 1
    assert serial_b.finish_reason == "eos"
    assert len(serial_b.generated_token_ids) == 3

    assert batch_model.calls == 3
    assert model_a.calls + model_b.calls == 4

    compare_request(
        "A",
        batch_result.requests[0],
        serial_a,
    )
    compare_request(
        "B",
        batch_result.requests[1],
        serial_b,
    )

    print(f"serial_forward_calls={model_a.calls + model_b.calls}")
    print(f"batch_forward_calls={batch_model.calls}")
    print("Real-model staggered EOS matches serial generation")


if __name__ == "__main__":
    main()