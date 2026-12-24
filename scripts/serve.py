from pathlib import Path
import torch
from transformers import AutoTokenizer
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid_serving.http_api import ModelHTTPServer
from squid_serving.session import (
    InMemorySessionStore,
    SessionManager,
)
from squid_serving.cache import InMemoryKVCacheManager
from squid_serving.scheduler import FIFOScheduler
import json
import os
from squid_serving.memory import MemoryBudgetManager
from squid_serving.lifecycle import TTLCacheLifecycle
from squid_serving.scheduler.continuous_dispatcher import (
    ContinuousOutputDispatcher,
)
from squid_serving.scheduler.continuous_runner import (
    ContinuousBatchRunner,
)
from squid_serving.scheduler.continuous_worker import (
    ContinuousBatchWorker,
)




SERVING_ROOT = Path(__file__).resolve().parents[1]
# 所以当前 Serving 依赖旁边 squid-llms 里的模型实现和权重目录，不是完全自包含的服务。
LLMS_ROOT = SERVING_ROOT.parent / "squid-llms"
MODEL_DIR = LLMS_ROOT / "data/model_pth/qwen3/qwen3-0_6b"

# 定位模型 → 加载组件 → 计算配置 → 装配 Server → 启动与关闭
def main():
    session_store = InMemorySessionStore()
    session_manager = SessionManager(session_store)
    kv_cache_manager = InMemoryKVCacheManager()


    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = load_qwen3_dir(
        MODEL_DIR,
        context_size=256,
        device=device,
    ).eval()
    scheduler = FIFOScheduler()

    config = json.loads(
        (MODEL_DIR / "config.json").read_text(encoding="utf-8")
    )
    dtype_size = torch.empty(
        (),
        dtype=next(model.parameters()).dtype,
    ).element_size()
    # 本次请求需要预留多少kv预算的单价
    # 预计 KV 字节数 = 预计 Token 数 × kv_bytes_per_token
    kv_bytes_per_token = (
        config["num_hidden_layers"]
        * 2
        * config["num_key_value_heads"]
        * config["head_dim"]
        * dtype_size
    )
    # KV Cache 的字节预算账本。
    memory_budget = MemoryBudgetManager(
        int(os.environ.get(
            "SQUID_KV_BUDGET_BYTES",
            str(64 * 1024 * 1024),
        ))
    )
    # 闲置TTL的惰性淘汰包装器
    cache_lifecycle = TTLCacheLifecycle(
        kv_cache_manager,
        memory_budget,
        ttl_seconds=float(os.environ.get(
            "SQUID_SESSION_KV_TTL_SECONDS",
            "3600",
        )),
    )

    continuous_runner = ContinuousBatchRunner(
        model=model,
        requests=[],
        device=device,
        max_batch_size=3,
    )
    continuous_worker = ContinuousBatchWorker(
        continuous_runner,
        eos_id=tokenizer.eos_token_id,
    )
    continuous_dispatcher = ContinuousOutputDispatcher(
        continuous_worker,
        max_token_queue=64,
    )




    server = ModelHTTPServer(
        ("127.0.0.1", 8000),
        model=model,
        tokenizer=tokenizer,
        device=device,
        session_manager=session_manager,
        kv_cache_manager=cache_lifecycle,
        scheduler=scheduler,
        memory_budget=memory_budget,
        kv_bytes_per_token=kv_bytes_per_token,
        request_timeout_seconds=float(os.environ.get(
            "SQUID_REQUEST_TIMEOUT_SECONDS",
            "30",
        )),
        continuous_dispatcher=continuous_dispatcher,
    )


    print("Squid-Serving listening on http://127.0.0.1:8000")

    try:
        cache_lifecycle.start_sweeper(
            interval_seconds=float(os.environ.get(
                "SQUID_KV_SWEEP_INTERVAL_SECONDS",
                "60",
            ))
        )
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.server_close()
        finally:
            cache_lifecycle.close()


if __name__ == "__main__":
    main()
