import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from squid.checkpoints.qwen import load_qwen2_5_dir
from squid.checkpoints.qwen3 import load_qwen3_dir
from squid.device import get_device, memory_snapshot
from squid.generate.benchmark import (
    measure_fixed_length_generation,
)
from squid.generate.chat import build_qwen_chat_prompt


MEDIAN_FIELDS = (
    "ttft_seconds",
    "decode_seconds",
    "decode_tokens_per_second",
    "total_seconds",
)


def build_prompt_text(prompt, repeat):
    if repeat < 1:
        raise ValueError("prompt-repeat 必须大于等于 1")
    return prompt * repeat


def validate_options(
    prompt_repeat,
    max_new_tokens,
    warmup_runs,
    measure_runs,
    context_size,
):
    if prompt_repeat < 1:
        raise ValueError("prompt-repeat 必须大于等于 1")
    if max_new_tokens < 1:
        raise ValueError("max-new-tokens 必须大于等于 1")
    if warmup_runs < 0:
        raise ValueError("warmup-runs 不能小于 0")
    if measure_runs < 1:
        raise ValueError("measure-runs 必须大于等于 1")
    if context_size < 1:
        raise ValueError("context-size 必须大于等于 1")


def calculate_median(records):
    if not records:
        raise ValueError("正式测量记录不能为空")
    return {
        field: statistics.median(
            record[field]
            for record in records
        )
        for field in MEDIAN_FIELDS
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="只输出 OK")
    parser.add_argument("--prompt-repeat", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measure-runs", type=int, default=5)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--model-family",
        choices=("qwen3", "qwen2"),
        default="qwen3",
    )
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    validate_options(
        args.prompt_repeat,
        args.max_new_tokens,
        args.warmup_runs,
        args.measure_runs,
        args.context_size,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = get_device()
    dtype = getattr(torch, args.dtype)
    prompt_text = build_prompt_text(
        args.prompt,
        args.prompt_repeat,
    )

    load_started_at = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if args.model_family == "qwen3":
        model = load_qwen3_dir(
            args.model_dir,
            context_size=args.context_size,
            device=device,
            dtype=dtype,
        )
        enable_thinking = False
    else:
        model = load_qwen2_5_dir(
            args.model_dir,
            context_size=args.context_size,
            device=device,
        )
        model = model.to(dtype=dtype)
        enable_thinking = None

    load_seconds = time.perf_counter() - load_started_at
    model.eval()
    load_memory = memory_snapshot(device)

    prompt = build_qwen_chat_prompt(
        tokenizer,
        [],
        prompt_text,
        enable_thinking=enable_thinking,
    )
    input_ids = tokenizer.encode(
        prompt,
        return_tensors="pt",
    )
    prompt_tokens = input_ids.shape[1]
    if prompt_tokens + args.max_new_tokens > args.context_size:
        raise ValueError(
            "prompt_tokens + max-new-tokens 超过 context-size: "
            f"{prompt_tokens} + {args.max_new_tokens} > "
            f"{args.context_size}"
        )

    input_ids = input_ids.to(device)
    ids_hash = hashlib.sha256(
        input_ids.detach().cpu().numpy().tobytes()
    ).hexdigest()

    records = []
    for index in range(args.warmup_runs + args.measure_runs):
        _, metrics = measure_fixed_length_generation(
            model,
            input_ids.clone(),
            max_new_tokens=args.max_new_tokens,
            context_size=args.context_size,
            use_cache=not args.no_cache,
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
        record for record in records
        if not record["is_warmup"]
    ]
    median = calculate_median(measured)

    report = {
        "model_dir": args.model_dir,
        "model_family": args.model_family,
        "model_class": type(model).__name__,
        "model_module": type(model).__module__,
        "parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "use_cache": not args.no_cache,
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "input_ids_sha256": ids_hash,
        "max_new_tokens": args.max_new_tokens,
        "warmup_runs": args.warmup_runs,
        "measure_runs": args.measure_runs,
        "load_seconds": load_seconds,
        "load_memory": load_memory,
        "records": records,
        "median": median,
    }
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("load_seconds:", round(load_seconds, 6))
    print("median:", json.dumps(median, indent=2))
    print("report:", output_path)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
