from pathlib import Path

import torch
from transformers import AutoTokenizer

from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.generate.engine import generate as generate_baseline

from squid_serving.runtime import run_generation

SERVING_ROOT = Path(__file__).resolve().parents[1]
LLMS_ROOT = SERVING_ROOT.parent / "squid-llms"
MODEL_DIR = LLMS_ROOT / "data/model_pth/qwen3/qwen3-0_6b"


def main():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(MODEL_DIR)

    device = torch.device("cpu")
    prompt = "The future of artificial intelligence is"
    max_new_tokens = 4

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()

    input_ids = tokenizer(
        prompt,
        return_tensors="pt",
    ).input_ids.to(device)

    eos_id = tokenizer.eos_token_id

    result = run_generation(
        model,
        input_ids.clone(),
        max_new_tokens=max_new_tokens,
        eos_id=eos_id,
    )

    baseline_output = generate_baseline(
        model,
        input_ids.clone(),
        max_new_tokens=max_new_tokens,
        context_size=256,
        temperature=0.0,
        eos_id=eos_id,
    )

    prompt_length = input_ids.shape[1]
    baseline_token_ids = baseline_output[
        0,
        prompt_length:,
    ].tolist()

    kv_token_count = result.past_kv[0][0].shape[2]

    print(f"prompt: {prompt}")
    print(f"prompt_token_count: {prompt_length}")
    print(f"new_token_ids: {result.generated_token_ids}")
    print(f"baseline_token_ids: {baseline_token_ids}")
    print(f"new_text: {tokenizer.decode(result.generated_token_ids)}")
    print(f"finish_reason: {result.finish_reason}")
    print(f"num_computed_tokens: {result.num_computed_tokens}")
    print(f"kv_token_count: {kv_token_count}")

    assert result.generated_token_ids == baseline_token_ids, (
        "新旧生成路径的 Token IDs 不一致："
        f"{result.generated_token_ids} != {baseline_token_ids}"
    )
    assert result.num_computed_tokens == kv_token_count, (
        "Sequence 计算进度与真实 KV 长度不一致："
        f"{result.num_computed_tokens} != {kv_token_count}"
    )

    print("M0.2 real model smoke passed")

if __name__ == "__main__":
    main()
