from pathlib import Path

import torch
from transformers import AutoTokenizer

from squid.checkpoints.qwen3 import load_qwen3_dir

from squid_serving.cache import (
    InMemoryKVCacheManager,
    SessionCacheEntry,
    resolve_cache_reuse,
)
from squid_serving.runtime import run_generation
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)


SERVING_ROOT = Path(__file__).resolve().parents[1]
LLMS_ROOT = SERVING_ROOT.parent / "squid-llms"
MODEL_DIR = LLMS_ROOT / "data/model_pth/qwen3/qwen3-0_6b"


def encode_messages(tokenizer, messages, device):
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    return encoded.input_ids.to(device)


def main():
    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()

    session_manager = SessionManager(InMemorySessionStore())
    cache_manager = InMemoryKVCacheManager()

    first_turn = session_manager.prepare_turn(
        None,
        "My favorite number is 42.",
    )
    first_input_ids = encode_messages(
        tokenizer,
        first_turn.messages,
        device,
    )

    first_result = run_generation(
        model,
        first_input_ids,
        max_new_tokens=8,
        eos_id=tokenizer.eos_token_id,
    )

    first_assistant_output = tokenizer.decode(
        first_result.generated_token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    session_manager.commit_turn(
        first_turn,
        first_assistant_output,
    )

    first_sequence_ids = (
        first_input_ids[0].tolist()
        + first_result.generated_token_ids
    )
    cache_manager.save(
        first_turn.session.session_id,
        SessionCacheEntry(
            token_ids=tuple(first_sequence_ids),
            past_kv=first_result.past_kv,
            cached_token_count=first_result.num_computed_tokens,
        ),
    )

    second_turn = session_manager.prepare_turn(
        first_turn.session.session_id,
        "What is my favorite number?",
    )
    second_full_ids = encode_messages(
        tokenizer,
        second_turn.messages,
        device,
    )
    second_full_list = second_full_ids[0].tolist()

    reuse = resolve_cache_reuse(
        cache_manager.get(second_turn.session.session_id),
        second_full_list,
    )

    assert reuse.reused_token_count == (
        first_result.num_computed_tokens
    ), "第二轮没有按预期复用第一轮已计算前缀"

    delta_input_ids = torch.tensor(
        [reuse.input_ids],
        dtype=torch.long,
        device=device,
    )

    reused_result = run_generation(
        model,
        delta_input_ids,
        max_new_tokens=16,
        eos_id=tokenizer.eos_token_id,
        past_kv=reuse.past_kv,
        position_offset=reuse.position_offset,
    )

    full_result = run_generation(
        model,
        second_full_ids.clone(),
        max_new_tokens=16,
        eos_id=tokenizer.eos_token_id,
    )

    reused_kv_count = reused_result.past_kv[0][0].shape[2]
    full_kv_count = full_result.past_kv[0][0].shape[2]

    print(f"first_prompt_token_count: {first_input_ids.shape[1]}")
    print(f"first_generated_count: {len(first_result.generated_token_ids)}")
    print(f"first_cached_token_count: {first_result.num_computed_tokens}")
    print(f"second_full_prompt_count: {second_full_ids.shape[1]}")
    print(f"reused_token_count: {reuse.reused_token_count}")
    print(f"delta_input_count: {delta_input_ids.shape[1]}")
    print(f"reused_token_ids: {reused_result.generated_token_ids}")
    print(f"full_recompute_token_ids: {full_result.generated_token_ids}")
    print(f"reused_computed_tokens: {reused_result.num_computed_tokens}")
    print(f"full_computed_tokens: {full_result.num_computed_tokens}")
    print(f"reused_kv_count: {reused_kv_count}")
    print(f"full_kv_count: {full_kv_count}")

    assert reused_result.generated_token_ids == (
        full_result.generated_token_ids
    ), "KV 复用与完整重算的 Token IDs 不一致"

    assert reused_result.num_computed_tokens == reused_kv_count
    assert full_result.num_computed_tokens == full_kv_count
    assert reused_kv_count == full_kv_count

    print("M0.6 cross-turn KV reuse smoke passed")


if __name__ == "__main__":
    main()
