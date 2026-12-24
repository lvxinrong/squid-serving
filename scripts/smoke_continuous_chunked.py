import torch

from smoke_continuous_worker import (
    MODEL_DIR,
    CountingModel,
    compare_past,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.runtime import run_generation
from squid_serving.scheduler.continuous import ContinuousRequestSpec
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
    ContinuousExecutionRequest,
)
from squid_serving.batch_types import BatchRequestContext


class RecordingModel(CountingModel):
    def __init__(self, model):
        super().__init__(model)
        self.max_forward_input_tokens = 0

    def __call__(self, input_ids, *args, **kwargs):
        forward_tokens = (
            input_ids.shape[0] * input_ids.shape[1]
        )
        self.max_forward_input_tokens = max(
            self.max_forward_input_tokens,
            forward_tokens,
        )
        return super().__call__(input_ids, *args, **kwargs)


def make_requests(inputs, num_tokens):
    arrivals = [0, 1]
    requests = []

    for index, (input_ids, count) in enumerate(
        zip(inputs, num_tokens)
    ):
        request_id = "A" if index == 0 else "B"
        requests.append(ContinuousExecutionRequest(
            spec=ContinuousRequestSpec(
                request_id=request_id,
                arrival_step=arrivals[index],
                num_tokens=count,
            ),
            context=BatchRequestContext(
                request_id=request_id,
                session_id=f"session-{request_id}",
                original_index=index,
                input_ids=input_ids[0].tolist(),
            ),
        ))

    return requests


def run_scenario(model, inputs, num_tokens, token_budget):
    model.calls = 0
    model.max_forward_input_tokens = 0

    runner = ContinuousBatchRunner(
        model=model,
        requests=make_requests(inputs, num_tokens),
        device=torch.device("cpu"),
        max_batch_size=2,
        max_tokens_per_step=token_budget,
    )
    run_result = runner.run()

    token_steps = {"A": [], "B": []}
    for event in runner.drain_token_events():
        token_steps[event.request_id].append(event.step)

    return (
        run_result.results,
        model.calls,
        model.max_forward_input_tokens,
        token_steps,
    )


def main():
    device = torch.device("cpu")
    model = RecordingModel(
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
            [[13, 14, 15, 16, 17]],
            dtype=torch.long,
            device=device,
        ),
    ]
    num_tokens = [4, 3]

    expected_results = [
        run_generation(
            model,
            input_ids,
            max_new_tokens=count,
            eos_id=None,
        )
        for input_ids, count in zip(inputs, num_tokens)
    ]

    full_results, full_calls, full_max_input, full_steps = (
        run_scenario(
            model,
            inputs,
            num_tokens,
            token_budget=None,
        )
    )
    (
        chunked_results,
        chunked_calls,
        chunked_max_input,
        chunked_steps,
    ) = run_scenario(
        model,
        inputs,
        num_tokens,
        token_budget=4,
    )

    for actual_results in (full_results, chunked_results):
        for actual, expected in zip(
            actual_results,
            expected_results,
        ):
            assert actual.generated_token_ids == (
                expected.generated_token_ids
            )
            assert actual.num_computed_tokens == (
                expected.num_computed_tokens
            )
            assert actual.finish_reason == (
                expected.finish_reason
            )

            physical_length = actual.past_kv[0][0].shape[2]
            pad_length = (
                physical_length - actual.num_computed_tokens
            )
            compare_past(
                actual.past_kv,
                expected.past_kv,
                pad_length,
            )

    assert full_steps == {
        "A": [0, 1, 2, 3],
        "B": [1, 1, 2],
    }
    assert chunked_steps == {
        "A": [0, 1, 2, 3],
        "B": [3, 3, 4],
    }

    assert full_calls == 5
    assert chunked_calls == 8
    assert full_max_input == 5
    assert chunked_max_input == 2

    # B 在 step 1 到达；分块使首 Token 推迟两个调度步，
    # 但 A 的输出节奏完全不变。
    assert full_steps["B"][0] - 1 == 0
    assert chunked_steps["B"][0] - 1 == 2
    assert full_steps["A"] == chunked_steps["A"]

    print(f"full_calls={full_calls}")
    print(f"chunked_calls={chunked_calls}")
    print(f"full_max_input={full_max_input}")
    print(f"chunked_max_input={chunked_max_input}")
    print(f"full_steps={full_steps}")
    print(f"chunked_steps={chunked_steps}")
    print("Real Qwen continuous chunked prefill matches baselines")


if __name__ == "__main__":
    main()
