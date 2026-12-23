import torch

from smoke_continuous_worker import (
    MODEL_DIR,
    CountingModel,
    GatedWorkerModel,
    compare_past,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.runtime import run_generation
from squid_serving.scheduler.continuous_dispatcher import (
    ContinuousOutputDispatcher,
)
from squid_serving.scheduler.continuous_runner import ContinuousBatchRunner
from squid_serving.scheduler.continuous_worker import ContinuousBatchWorker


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
    dispatcher = ContinuousOutputDispatcher(
        worker,
        max_token_queue=16,
    )
    worker.start()
    dispatcher.start()

    channels = {}
    contexts = {}
    results = {}
    event_token_ids = {}

    try:
        for index in range(2):
            request_id = f"dispatcher-{index}"
            channels[request_id] = dispatcher.submit(
                request_id=request_id,
                session_id=f"dispatcher-session-{index}",
                input_ids=inputs[index][0].tolist(),
                num_tokens=num_tokens[index],
            )

        assert worker_model.decode_started.wait(timeout=10)

        channels["dispatcher-2"] = dispatcher.submit(
            request_id="dispatcher-2",
            session_id="dispatcher-session-2",
            input_ids=inputs[2][0].tolist(),
            num_tokens=num_tokens[2],
        )
        worker_model.release_decode.set()

        for index in range(3):
            request_id = f"dispatcher-{index}"
            channel = channels[request_id]
            events = [
                channel.get_token(timeout=30)
                for _ in range(num_tokens[index])
            ]
            context, result = channel.get_completion(timeout=30)

            assert all(
                event.request_id == request_id
                for event in events
            )
            contexts[request_id] = context
            results[request_id] = result
            event_token_ids[request_id] = [
                event.token_id
                for event in events
            ]
    finally:
        worker_model.release_decode.set()
        try:
            dispatcher.close()
        finally:
            worker.close()

    worker_calls = model.calls
    assert worker_calls == 5
    assert all(
        not channel.overflowed.is_set()
        for channel in channels.values()
    )
    assert [
        contexts[f"dispatcher-{index}"].original_index
        for index in range(3)
    ] == [0, 1, 2]

    for index, expected in enumerate(expected_results):
        request_id = f"dispatcher-{index}"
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
            f"dispatcher_request_{index}_generated="
            f"{actual.generated_token_ids}"
        )
        print(
            f"dispatcher_request_{index}_max_kv_diff={max_diff}"
        )

    schedule_events = worker.drain_schedule_events()
    assert any(
        event.step == 2
        and event.action == "prefill"
        and event.request_ids == ("dispatcher-2",)
        for event in schedule_events
    )

    assert runner.requests == []
    assert runner.all_results == {}
    assert runner.events == []
    assert runner.token_events == []
    assert runner.state is None

    print(f"serial_calls={serial_calls}")
    print(f"worker_calls={worker_calls}")
    print(f"dispatcher_event_token_ids={event_token_ids}")
    print("Background dispatcher matches serial Qwen generation")


if __name__ == "__main__":
    main()
