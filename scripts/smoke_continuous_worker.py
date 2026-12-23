from pathlib import Path
import threading

import torch

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.runtime import run_generation
from squid_serving.scheduler.continuous_runner import ContinuousBatchRunner
from squid_serving.scheduler.continuous_worker import ContinuousBatchWorker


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


class GatedWorkerModel:
    def __init__(self, model):
        self.model = model
        self.decode_started = threading.Event()
        self.release_decode = threading.Event()
        self.blocked = False

    def __call__(self, *args, **kwargs):
        if (
            kwargs.get("past_kv") is not None
            and not self.blocked
        ):
            self.blocked = True
            self.decode_started.set()
            if not self.release_decode.wait(timeout=10):
                raise RuntimeError("真实 Qwen Decode 等待超时")

        return self.model(*args, **kwargs)


def compare_past(batch_past, serial_past, pad_length):
    max_diff = 0.0

    for batch_layer, serial_layer in zip(
        batch_past,
        serial_past,
    ):
        for batch_tensor, serial_tensor in zip(
            batch_layer,
            serial_layer,
        ):
            current = batch_tensor[
                0:1,
                :,
                pad_length:,
                :,
            ]
            torch.testing.assert_close(
                current,
                serial_tensor,
                rtol=1e-4,
                atol=1e-4,
            )
            max_diff = max(
                max_diff,
                (current - serial_tensor).abs().max().item(),
            )

    return max_diff


def main():
    device = torch.device("cpu")
    model = CountingModel(
        load_qwen3_dir(
            MODEL_DIR,
            context_size=256,
            device=device,
        ).eval()
    )

    inputs = [
        torch.tensor(
            [[1, 2]],
            dtype=torch.long,
            device=device,
        ),
        torch.tensor(
            [[5, 6]],
            dtype=torch.long,
            device=device,
        ),
        torch.tensor(
            [[13, 14]],
            dtype=torch.long,
            device=device,
        ),
    ]
    num_tokens = [3, 4, 3]

    model.calls = 0
    expected_results = [
        run_generation(
            model,
            input_ids,
            max_new_tokens=num_new_tokens,
            eos_id=None,
        )
        for input_ids, num_new_tokens in zip(
            inputs,
            num_tokens,
        )
    ]
    serial_calls = model.calls
    assert serial_calls == 10

    model.calls = 0
    worker_model = GatedWorkerModel(model)
    runner = ContinuousBatchRunner(
        model=worker_model,
        requests=[],
        device=device,
        max_batch_size=3,
    )
    worker = ContinuousBatchWorker(runner)
    worker.start()

    try:
        for index in range(2):
            worker.submit(
                request_id=f"worker-{index}",
                session_id=f"worker-session-{index}",
                input_ids=inputs[index][0].tolist(),
                num_tokens=num_tokens[index],
            )

        assert worker_model.decode_started.wait(timeout=10)

        worker.submit(
            request_id="worker-2",
            session_id="worker-session-2",
            input_ids=inputs[2][0].tolist(),
            num_tokens=num_tokens[2],
        )
        worker_model.release_decode.set()

        contexts = {}
        results = {}
        for _ in range(3):
            context, result = worker.get_completion(timeout=30)
            contexts[context.request_id] = context
            results[context.request_id] = result

        token_events = [
            worker.get_token_event(timeout=10)
            for _ in range(10)
        ]
    finally:
        worker_model.release_decode.set()
        worker.close()

    worker_calls = model.calls
    assert worker_calls == 5
    assert len(token_events) == 10
    assert [
        contexts[f"worker-{index}"].original_index
        for index in range(3)
    ] == [0, 1, 2]

    event_token_ids = {
        f"worker-{index}": []
        for index in range(3)
    }
    for event in token_events:
        event_token_ids[event.request_id].append(event.token_id)

    assert [
        (event.step, event.phase)
        for event in token_events
        if event.request_id == "worker-2"
    ] == [
        (2, "prefill"),
        (2, "decode"),
        (3, "decode"),
    ]

    for index, expected in enumerate(expected_results):
        request_id = f"worker-{index}"
        actual = results[request_id]

        assert actual.generated_token_ids == (
            expected.generated_token_ids
        )
        assert actual.num_computed_tokens == (
            expected.num_computed_tokens
        )
        assert actual.finish_reason == expected.finish_reason
        assert event_token_ids[request_id] == (
            actual.generated_token_ids
        )

        physical_length = actual.past_kv[0][0].shape[2]
        pad_length = physical_length - actual.num_computed_tokens
        max_diff = compare_past(
            actual.past_kv,
            expected.past_kv,
            pad_length,
        )

        print(
            f"worker_request_{index}_generated="
            f"{actual.generated_token_ids}"
        )
        print(f"worker_request_{index}_pad_length={pad_length}")
        print(f"worker_request_{index}_max_kv_diff={max_diff}")

    schedule_events = worker.drain_schedule_events()
    assert any(
        event.step == 2
        and event.action == "prefill"
        and event.request_ids == ("worker-2",)
        for event in schedule_events
    )

    assert runner.pending == []
    assert runner.waiting == []
    assert runner.requests == []
    assert runner.finished == set()
    assert runner.all_results == {}
    assert runner.events == []
    assert runner.token_events == []
    assert runner.state is None

    print(f"serial_calls={serial_calls}")
    print(f"worker_calls={worker_calls}")
    print(f"worker_event_token_ids={event_token_ids}")
    print("Background worker matches serial Qwen generation")


if __name__ == "__main__":
    main()
