import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from squid.device import get_device, memory_snapshot
from squid.generate.benchmark import measure_fixed_length_generation
from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe_params import model_parameter_report


DEFAULT_CONFIG = {
    "vocab_size": 4096,
    "emb_dim": 128,
    "ffn_dim": 256,
    "n_heads": 8,
    "n_kv_heads": 4,
    "n_layers": 4,
    "head_dim": 16,
    "num_experts": 4,
    "top_k": 2,
    "context_length": 1024,
    "drop_rate": 0.0,
    "tie_word_embeddings": True,
    "attention_type": "gqa",
    "kv_lora_rank": 4,
    "qk_nope_head_dim": 2,
    "qk_rope_head_dim": 2,
    "v_head_dim": 4,
}

MEDIAN_FIELDS = (
    "ttft_seconds",
    "decode_seconds",
    "decode_tokens_per_second",
    "total_seconds",
)


def build_models(cfg):
    torch.manual_seed(123)
    dense = GPTModelV5({
        **cfg,
        "ffn_type": "dense",
    })
    moe = GPTModelV5({
        **cfg,
        "ffn_type": "moe",
    })

    with torch.no_grad():
        for name, parameter in dense.named_parameters():
            if ".ffn." not in name:
                moe.get_parameter(name).copy_(parameter)

        for dense_block, moe_block in zip(
            dense.trf_block,
            moe.trf_block,
        ):
            moe_block.ffn.shared_expert.load_state_dict(
                dense_block.ffn.state_dict()
            )

    return dense, moe


def calculate_median(records):
    return {
        field: statistics.median(
            record[field]
            for record in records
        )
        for field in MEDIAN_FIELDS
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ffn-type",
        choices=("dense", "moe"),
        required=True,
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-tokens", type=int, default=541)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measure-runs", type=int, default=5)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--attention-type",
        choices=("gqa", "mla", "linear", "gated_delta", "selective_ssm"),
        default="gqa",
    )
    args = parser.parse_args()

    if args.prompt_tokens < 1:
        raise ValueError("prompt-tokens 必须大于等于 1")
    if args.max_new_tokens < 1:
        raise ValueError("max-new-tokens 必须大于等于 1")
    if args.warmup_runs < 0 or args.measure_runs < 1:
        raise ValueError("warmup / measure 次数不合法")

    if (
        args.prompt_tokens + args.max_new_tokens
        > DEFAULT_CONFIG["context_length"]
    ):
        raise ValueError("prompt + 新 Token 超过 context_length")

    device = get_device()
    dtype = getattr(torch, args.dtype)

    config = {
        **DEFAULT_CONFIG,
        "attention_type": args.attention_type,
    }
    dense, moe = build_models(config)
    model = dense if args.ffn_type == "dense" else moe

    load_started_at = time.perf_counter()
    model = model.to(
        device=device,
        dtype=dtype,
    )
    model.eval()
    load_seconds = time.perf_counter() - load_started_at
    load_memory = memory_snapshot(device)

    input_ids = torch.arange(
        args.prompt_tokens,
        device=device,
    ).remainder(
        DEFAULT_CONFIG["vocab_size"]
    ).unsqueeze(0)

    ids_hash = hashlib.sha256(
        input_ids.detach().cpu().numpy().tobytes()
    ).hexdigest()

    records = []
    for index in range(args.warmup_runs + args.measure_runs):
        _, metrics = measure_fixed_length_generation(
            model,
            input_ids.clone(),
            max_new_tokens=args.max_new_tokens,
            context_size=DEFAULT_CONFIG["context_length"],
            use_cache=True,
            temperature=0.0,
        )
        metrics["memory"] = memory_snapshot(device)
        metrics["is_warmup"] = index < args.warmup_runs
        records.append(metrics)

        label = "warmup" if metrics["is_warmup"] else "measure"
        print(
            label,
            f"ttft={metrics['ttft_seconds']:.6f}",
            f"decode={metrics['decode_seconds']:.6f}",
            f"decode_tps={metrics['decode_tokens_per_second']:.3f}",
            f"total={metrics['total_seconds']:.6f}",
        )

    measured = [
        record
        for record in records
        if not record["is_warmup"]
    ]
    median = calculate_median(measured)

    report = {
        "model_class": type(model).__name__,
        "model_module": type(model).__module__,
        "ffn_type": args.ffn_type,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "model_config": config,
        "parameter_report": model_parameter_report(model),
        "prompt_tokens": args.prompt_tokens,
        "input_ids_sha256": ids_hash,
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "measure_runs": args.measure_runs,
        "use_cache": True,
        "load_seconds": load_seconds,
        "load_memory": load_memory,
        "records": records,
        "median": median,
        "attention_type": args.attention_type,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("load_seconds:", round(load_seconds, 6))
    print("parameter_report:", json.dumps(
        report["parameter_report"],
        ensure_ascii=False,
    ))
    print("median:", json.dumps(median, indent=2))
    print("report:", output_path)


if __name__ == "__main__":
    main()
