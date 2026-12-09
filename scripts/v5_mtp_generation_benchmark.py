import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from squid.checkpoints.store import load_checkpoint
from squid.device import (
    get_device,
    memory_snapshot,
    reset_peak_memory_stats,
)
from squid.generate.benchmark import (
    measure_fixed_length_generation,
    synchronize,
)
from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe_params import model_parameter_report
from squid.model.v5_forge.mtp.mtp_decode import generate_with_mtp


MEDIAN_FIELDS = (
    "ttft_seconds",
    "decode_seconds",
    "decode_tokens_per_second",
    "total_seconds",
)


def measure_mtp_generation(model, idx, max_new_tokens):
    device = idx.device
    first_token_at = None
    last_token_at = None

    def on_token(_):
        nonlocal first_token_at, last_token_at

        synchronize(device)
        now = time.perf_counter()

        if first_token_at is None:
            first_token_at = now
        last_token_at = now

    with torch.no_grad():
        synchronize(device)
        started_at = time.perf_counter()

        actual, stats, trace = generate_with_mtp(
            model,
            idx,
            max_new_tokens=max_new_tokens,
            return_trace=True,
            on_token=on_token,
        )

        synchronize(device)
        finished_at = time.perf_counter()

    assert first_token_at is not None
    assert last_token_at is not None

    decode_tokens = max_new_tokens - 1
    decode_seconds = last_token_at - first_token_at

    metrics = {
        "generated_tokens": max_new_tokens,
        "decode_tokens": decode_tokens,
        "ttft_seconds": first_token_at - started_at,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": (
            decode_tokens / decode_seconds
            if decode_tokens > 0
            else None
        ),
        "total_seconds": finished_at - started_at,
    }

    return actual, metrics, stats, trace


def gqa_cache_bytes(num_layers, num_tokens, cfg, dtype):
    element_size = torch.tensor([], dtype=dtype).element_size()

    return (
        num_layers
        * 2
        * cfg["n_kv_heads"]
        * num_tokens
        * cfg["head_dim"]
        * element_size
    )


def median(records, field):
    values = [
        record[field]
        for record in records
        if record[field] is not None
    ]
    return statistics.median(values) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="data/model_pth/v5_forge/mtp_smoke_starts_1k.pt",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt-ids", default="1,2,3")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measure-runs", type=int, default=5)
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="float32",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 2:
        raise ValueError("max-new-tokens 至少为 2，才能计算 Decode TPS")
    if args.warmup_runs < 0 or args.measure_runs < 1:
        raise ValueError("warmup / measure 次数不合法")

    device = get_device()
    dtype = getattr(torch, args.dtype)

    load_started_at = time.perf_counter()
    checkpoint = load_checkpoint(args.checkpoint)
    cfg = checkpoint["config"]
    model = GPTModelV5(cfg).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device=device, dtype=dtype)
    model.eval()
    load_seconds = time.perf_counter() - load_started_at

    if (
        len(args.prompt_ids.split(",")) + args.max_new_tokens
        > cfg["context_length"]
    ):
        raise ValueError("prompt + 新 Token 超过 context_length")

    prompt_ids = [
        int(value)
        for value in args.prompt_ids.split(",")
    ]
    prompt = torch.tensor([prompt_ids], device=device)

    ids_hash = hashlib.sha256(
        prompt.detach().cpu().numpy().tobytes()
    ).hexdigest()

    load_memory = memory_snapshot(device)
    reset_peak_memory_stats(device)

    records = []

    for index in range(args.warmup_runs + args.measure_runs):
        for arm in ("baseline", "mtp"):
            if arm == "baseline":
                actual, metrics = measure_fixed_length_generation(
                    model,
                    prompt.clone(),
                    max_new_tokens=args.max_new_tokens,
                    context_size=cfg["context_length"],
                    use_cache=True,
                    temperature=0.0,
                )
                stats = None
                trace = None
            else:
                actual, metrics, stats, trace = measure_mtp_generation(
                    model,
                    prompt.clone(),
                    max_new_tokens=args.max_new_tokens,
                )

            metrics["arm"] = arm
            metrics["is_warmup"] = index < args.warmup_runs
            metrics["memory"] = memory_snapshot(device)

            if stats is not None:
                metrics["stats"] = stats
                metrics["trace"] = trace

                rounds = stats["rounds"]
                accepted = stats["accepted"]
                rejected = stats["rejected"]
                advanced_tokens = 2 * accepted + rejected

                metrics["acceptance_rate"] = accepted / rounds
                metrics["tokens_per_round"] = advanced_tokens / rounds

                assert advanced_tokens == args.max_new_tokens

            main_cache = gqa_cache_bytes(
                cfg["n_layers"],
                prompt.shape[1] + args.max_new_tokens,
                cfg,
                dtype,
            )
            mtp_cache = (
                gqa_cache_bytes(1, stats["rounds"], cfg, dtype)
                if stats is not None
                else 0
            )

            metrics["main_cache_estimate_bytes"] = main_cache
            metrics["mtp_cache_estimate_bytes"] = mtp_cache
            metrics["total_cache_estimate_bytes"] = main_cache + mtp_cache
            metrics["arm"] = arm
            metrics["output"] = actual.detach().cpu().tolist()

            if arm == "mtp":
                assert records[-1]["arm"] == "baseline"
                assert records[-1]["output"] == metrics["output"]

            records.append(metrics)

            print(
                arm,
                "warmup" if metrics["is_warmup"] else "measure",
                f"ttft={metrics['ttft_seconds']:.6f}",
                f"decode={metrics['decode_seconds']:.6f}",
                f"tps={metrics['decode_tokens_per_second']:.3f}",
                f"total={metrics['total_seconds']:.6f}",
                f"cache={metrics['total_cache_estimate_bytes']}",
            )

    measured = [
        record for record in records
        if not record["is_warmup"]
    ]

    median_report = {}
    for arm in ("baseline", "mtp"):
        arm_records = [
            record for record in measured
            if record["arm"] == arm
        ]

        median_report[arm] = {
            field: median(arm_records, field)
            for field in MEDIAN_FIELDS
        }

        if arm == "mtp":
            median_report[arm]["acceptance_rate"] = median(
                arm_records,
                "acceptance_rate",
            )
            median_report[arm]["tokens_per_round"] = median(
                arm_records,
                "tokens_per_round",
            )

    report = {
        "checkpoint": args.checkpoint,
        "device": str(device),
        "dtype": str(dtype),
        "model_config": cfg,
        "parameter_report": model_parameter_report(model),
        "prompt_ids": prompt_ids,
        "input_ids_sha256": ids_hash,
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "measure_runs": args.measure_runs,
        "load_seconds": load_seconds,
        "load_memory": load_memory,
        "cache_accounting": "theoretical_gqa_layout",
        "records": records,
        "median": median_report,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("load_seconds:", round(load_seconds, 6))
    print("median:", json.dumps(median_report, indent=2))
    print("report:", output_path)


if __name__ == "__main__":
    main()
