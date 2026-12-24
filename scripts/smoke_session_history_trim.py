import torch
from transformers import AutoTokenizer

from smoke_session_cache_reuse import (
    MODEL_DIR,
    encode_messages,
)
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import generate as generate_baseline
from squid_serving.runtime import run_generation
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)


def main():
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()

    manager = SessionManager(InMemorySessionStore())

    first_turn = manager.prepare_turn(
        None,
        "My favorite number is 42.",
    )
    manager.commit_turn(
        first_turn,
        "Your favorite number is 42.",
    )

    second_turn = manager.prepare_turn(
        first_turn.session.session_id,
        "What is my favorite number?",
    )
    manager.commit_turn(second_turn, "42.")

    third_turn = manager.prepare_turn(
        first_turn.session.session_id,
        "Summarize this conversation.",
    )

    assert len(third_turn.messages) == 5

    # 删除最早一轮 user + assistant，只保留第二轮和本轮问题。
    trimmed_messages = third_turn.messages[2:]
    assert trimmed_messages == [
        {
            "role": "user",
            "content": "What is my favorite number?",
        },
        {
            "role": "assistant",
            "content": "42.",
        },
        {
            "role": "user",
            "content": "Summarize this conversation.",
        },
    ]

    input_ids = encode_messages(
        tokenizer,
        trimmed_messages,
        device,
    )

    result = run_generation(
        model,
        input_ids.clone(),
        max_new_tokens=16,
        eos_id=tokenizer.eos_token_id,
    )

    baseline_output = generate_baseline(
        model,
        input_ids.clone(),
        max_new_tokens=16,
        context_size=256,
        temperature=0.0,
        eos_id=tokenizer.eos_token_id,
    )
    baseline_token_ids = baseline_output[
        0,
        input_ids.shape[1]:,
    ].tolist()

    kv_token_count = result.past_kv[0][0].shape[2]

    print(f"trimmed_messages: {trimmed_messages}")
    print(f"prompt_token_count: {input_ids.shape[1]}")
    print(f"new_token_ids: {result.generated_token_ids}")
    print(f"baseline_token_ids: {baseline_token_ids}")
    print(f"num_computed_tokens: {result.num_computed_tokens}")
    print(f"kv_token_count: {kv_token_count}")

    assert result.generated_token_ids == baseline_token_ids
    assert result.num_computed_tokens == kv_token_count

    print("Session trimmed-history full recompute smoke passed")


if __name__ == "__main__":
    main()
