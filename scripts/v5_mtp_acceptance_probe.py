"""V5-C3：比较多组 Prompt 的 MTP 接受率，不计时。

near 只表示接近 smoke 单序列，OOD 只表示离开该训练序列。
接受率不表示模型回答正确率，也不表示推理提速。
"""

from pathlib import Path

import torch

from squid.checkpoints.store import load_checkpoint
from squid.generate.engine import generate
from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.mtp.mtp_decode import generate_with_mtp


CKPT = Path("data/model_pth/v5_forge/mtp_smoke_starts_1k.pt")
MAX_NEW_TOKENS = 8

GROUPS = {
    "near": [
        [1, 2, 3],
        [2, 3, 4],
        [4, 5, 6],
        [6, 7, 8],
    ],
    "ood": [
        [20, 21, 22],
        [30, 31, 32],
        [50, 51, 52],
    ],
}

checkpoint = load_checkpoint(CKPT)
cfg = checkpoint["config"]
model = GPTModelV5(cfg).eval()
model.load_state_dict(checkpoint["model_state_dict"])

print("meta:", checkpoint["meta"])
print("mtp_enabled:", cfg.get("mtp_enabled"), "n_layers:", cfg.get("n_layers"))


def run_probe(prompt_ids):
    prompt = torch.tensor([prompt_ids])

    baseline = generate(
        model,
        prompt.clone(),
        max_new_tokens=MAX_NEW_TOKENS,
        context_size=cfg["context_length"],
        temperature=0.0,
    )
    actual, stats, trace = generate_with_mtp(
        model,
        prompt.clone(),
        max_new_tokens=MAX_NEW_TOKENS,
        return_trace=True,
    )

    assert torch.equal(actual, baseline)

    rounds = stats["rounds"]
    accepted = stats["accepted"]
    rejected = stats["rejected"]
    advanced_tokens = 2 * accepted + rejected

    assert rounds > 0
    assert accepted + rejected == rounds
    assert advanced_tokens == MAX_NEW_TOKENS

    first_rejection = next(
        (row for row in trace if not row["accepted"]),
        None,
    )

    return {
        "rounds": rounds,
        "accepted": accepted,
        "rejected": rejected,
        "advanced_tokens": advanced_tokens,
        "acceptance_rate": accepted / rounds,
        "tokens_per_round": advanced_tokens / rounds,
        "first_rejection": first_rejection,
        "output": actual.tolist(),
    }


for group_name, prompts in GROUPS.items():
    totals = {
        "rounds": 0,
        "accepted": 0,
        "rejected": 0,
        "advanced_tokens": 0,
    }

    print(f"\n=== {group_name} ===")

    for prompt_ids in prompts:
        result = run_probe(prompt_ids)

        for key in totals:
            totals[key] += result[key]

        print(
            prompt_ids,
            f"rounds={result['rounds']}",
            f"accepted={result['accepted']}",
            f"rejected={result['rejected']}",
            f"rate={result['acceptance_rate']:.3f}",
            f"tokens/round={result['tokens_per_round']:.3f}",
            f"output={result['output']}",
        )

        if result["first_rejection"] is not None:
            print("  first_rejection:", result["first_rejection"])

    rounds = totals["rounds"]
    accepted = totals["accepted"]
    rejected = totals["rejected"]
    advanced_tokens = totals["advanced_tokens"]

    print(
        f"{group_name}_summary:",
        f"rounds={rounds}",
        f"accepted={accepted}",
        f"rejected={rejected}",
        f"rate={accepted / rounds:.3f}",
        f"tokens/round={advanced_tokens / rounds:.3f}",
    )
