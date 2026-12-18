from pathlib import Path

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import sample_next


SERVING_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = (
    SERVING_ROOT.parent
    / "squid-llms"
    / "data/model_pth/qwen3/qwen3-0_6b"
)


class CountingModel:
    def __init__(self, model):
        self.model = model
        self.calls: int = 0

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

    with torch.no_grad():
        serial_results = [
            model(
                input_a,
                past_kv=None,
                use_cache=True,
                position_offset=0,
            ),
            model(
                input_b,
                past_kv=None,
                use_cache=True,
                position_offset=0,
            ),
        ]
        serial_forward_calls = model.calls

        model.calls = 0
        batch_logits, batch_past_kv = model(
            batch_input,
            past_kv=None,
            use_cache=True,
            position_offset=0,
        )
        batch_forward_calls = model.calls

    assert serial_forward_calls == 2
    assert batch_forward_calls == 1
    assert batch_input.shape == (2, 4)
    assert batch_logits.shape[0] == 2
    assert batch_logits.shape[1] == 4

    logits_diffs = []
    kv_diffs = []

    for index, (serial_logits, serial_past_kv) in enumerate(
        serial_results
    ):
        current_logits = batch_logits[index:index + 1]

        torch.testing.assert_close(
            current_logits,
            serial_logits,
            rtol=1e-4,
            atol=1e-4,
        )
        logits_diffs.append(
            (current_logits - serial_logits).abs().max().item()
        )

        assert len(batch_past_kv) == len(serial_past_kv)

        for batch_layer, serial_layer in zip(
            batch_past_kv,
            serial_past_kv,
        ):
            for batch_tensor, serial_tensor in zip(
                batch_layer,
                serial_layer,
            ):
                assert batch_tensor.shape[0] == 2
                assert batch_tensor.shape[2] == 4
                assert (
                    batch_tensor.shape[1:]
                    == serial_tensor.shape[1:]
                )

                current_tensor = batch_tensor[index:index + 1]

                torch.testing.assert_close(
                    current_tensor,
                    serial_tensor,
                    rtol=1e-5,
                    atol=1e-5,
                )
                kv_diffs.append(
                    (current_tensor - serial_tensor)
                    .abs()
                    .max()
                    .item()
                )

    for index, (serial_logits, _) in enumerate(serial_results):
        serial_next = sample_next(
            serial_logits[:, -1, :],
            temperature=0.0,
        )
        batch_next = sample_next(
            batch_logits[index:index + 1, -1, :],
            temperature=0.0,
        )

        assert torch.equal(serial_next, batch_next)

    print(f"serial_forward_calls={serial_forward_calls}")
    print(f"batch_forward_calls={batch_forward_calls}")
    print(f"batch_input_shape={tuple(batch_input.shape)}")
    print(f"batch_logits_shape={tuple(batch_logits.shape)}")
    print(f"max_logits_diff={max(logits_diffs)}")
    print(f"max_kv_diff={max(kv_diffs)}")
    print("B=2 shared prefill matches two serial prefill calls")


if __name__ == "__main__":
    main()
