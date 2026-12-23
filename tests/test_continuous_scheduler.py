from squid_serving.scheduler.continuous import (
    ContinuousBatchScheduler,
    ContinuousRequestSpec,
)




def test_continuous_scheduler_joins_and_finishes_requests():
    scheduler = ContinuousBatchScheduler(
        requests=[
            ContinuousRequestSpec(
                request_id="A",
                arrival_step=0,
                num_tokens=3,
            ),
            ContinuousRequestSpec(
                request_id="B",
                arrival_step=0,
                num_tokens=4,
            ),
            ContinuousRequestSpec(
                request_id="C",
                arrival_step=2,
                num_tokens=3,
            ),
        ],
        max_batch_size=3,
    )

    events = scheduler.run()

    assert [
        (event.step, event.action, event.request_ids)
        for event in events
    ] == [
        (0, "prefill", ("A", "B")),
        (0, "decode", ("A", "B")),
        (1, "decode", ("A", "B")),
        (2, "prefill", ("C",)),
        (2, "decode", ("A", "B", "C")),
        (2, "finish", ("A",)),
        (3, "decode", ("B", "C")),
        (3, "finish", ("B",)),
        (4, "decode", ("C",)),
        (4, "finish", ("C",)),
    ]

