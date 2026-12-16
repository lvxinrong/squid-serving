from pathlib import Path

import torch
from transformers import AutoTokenizer

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import generate as generate_baseline

from squid_serving.runtime import run_generation
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)

SERVING_ROOT = Path(__file__).resolve().parents[1]
LLMS_ROOT = SERVING_ROOT.parent / "squid-llms"
MODEL_DIR = LLMS_ROOT / "data/model_pth/qwen3/qwen3-0_6b"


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
        None, "My favorite number is 42.",
    )
    manager.commit_turn(first_turn, "Your favorite number is 42.",)

    second_turn = manager.prepare_turn(
        first_turn.session.session_id,
        "What is my favorite number?",
    )

    expected_messages = [
        {
            "role": "user",
            "content": "My favorite number is 42.",
        },
        {
            "role": "assistant",
            "content": "Your favorite number is 42.",
        },
        {
            "role": "user",
            "content": "What is my favorite number?",
        },
    ]

    assert second_turn.messages == expected_messages

    encoded = tokenizer.apply_chat_template(
        second_turn.messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = encoded.input_ids.to(device)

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

    print(f"session_id: {second_turn.session.session_id}")
    print(f"messages: {second_turn.messages}")
    print(f"prompt_token_count: {input_ids.shape[1]}")
    print(f"new_token_ids: {result.generated_token_ids}")
    print(f"baseline_token_ids: {baseline_token_ids}")
    print(f"finish_reason: {result.finish_reason}")
    print(f"num_computed_tokens: {result.num_computed_tokens}")
    print(f"kv_token_count: {kv_token_count}")

    assert result.generated_token_ids == baseline_token_ids, (
        "Session 完整重算与独立基线的 Token IDs 不一致："
        f"{result.generated_token_ids} != {baseline_token_ids}"
    )
    assert result.num_computed_tokens == kv_token_count

    print("M0.5 full-history recompute smoke passed")

if __name__ == "__main__":
    main()