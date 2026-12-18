from pathlib import Path

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.runtime import run_generation
from squid_serving.batch_runtime import run_static_batch


SERVING_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = (
    SERVING_ROOT.parent
    / "squid-llms"
    / "data/model_pth/qwen3/qwen3-0_6b"
)


class CountingModel:
    def __init__(self, model):
        self.model = model
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.model(*args, **kwargs)

def main():
    device = torch.device("cpu")
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()
    model = CountingModel(model)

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
    batch_input = torch.cat([input_a, input_b], dim=0)
    max_new_tokens = 4

    serial_results = [
        run_generation(
            model,
            input_a,
            max_new_tokens=max_new_tokens,
            eos_id=None,
        ),
        run_generation(
            model,
            input_b,
            max_new_tokens=max_new_tokens,
            eos_id=None,
        ),
    ]
    serial_forward_calls = model.calls

    model.calls = 0
    batch_result = run_static_batch(
        model,
        batch_input,
        max_new_tokens,
    )
    batch_forward_calls = model.calls

    batch_steps = batch_result.generated_steps
    batch_past_kv = batch_result.past_kv
    batch_computed = batch_result.num_computed_tokens

    serial_steps = [
        [
            result.generated_token_ids[step]
            for result in serial_results
        ]
        for step in range(max_new_tokens)
    ]

    assert batch_steps == serial_steps
    assert serial_forward_calls == 2 * max_new_tokens
    assert batch_forward_calls == max_new_tokens

    for result in serial_results:
        assert batch_computed == result.num_computed_tokens

    kv_diffs = []

    for batch_layer, serial_layer_a, serial_layer_b in zip(
        batch_past_kv,
        serial_results[0].past_kv,
        serial_results[1].past_kv,
    ):
        for batch_tensor, serial_tensor_a, serial_tensor_b in zip(
            batch_layer,
            serial_layer_a,
            serial_layer_b,
        ):
            assert batch_tensor.shape[0] == 2
            assert batch_tensor.shape[2] == (
                batch_input.shape[1] + max_new_tokens - 1
            )

            for index, serial_tensor in enumerate((
                serial_tensor_a,
                serial_tensor_b,
            )):
                current_tensor = batch_tensor[index:index + 1]

                torch.testing.assert_close(
                    current_tensor,
                    serial_tensor,
                    rtol=1e-4,
                    atol=1e-4,
                )
                kv_diffs.append(
                    (current_tensor - serial_tensor)
                    .abs()
                    .max()
                    .item()
                )

    print(f"serial_steps={serial_steps}")
    print(f"batch_steps={batch_steps}")
    print(f"serial_forward_calls={serial_forward_calls}")
    print(f"batch_forward_calls={batch_forward_calls}")
    print(f"num_computed_tokens={batch_computed}")
    print(f"max_kv_diff={max(kv_diffs)}")
    print("B=2 fixed-length generation matches serial generation")


if __name__ == "__main__":
    main()
