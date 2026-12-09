"""V5-C3 第二步：用真实训练过的 MTP 权重，量一次接受率。

只量接受率和每轮 token 数，不计时 —— TTFT / TPS 是下一步。
prompt 必须是训练序列 [[1,2,3,4,5,6,7,8]] 的前缀，
所以这个数字是"背书序列上的接受率"，不是语言接受率。
"""

from pathlib import Path

import torch

from squid.checkpoints.store import load_checkpoint
from squid.generate.engine import generate
from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.mtp.mtp_decode import generate_with_mtp

CKPT = Path("data/model_pth/v5_forge/mtp_smoke.pt")

# store.load_model 硬编码 v1 的 GPTModel，这里必须自己按 config 重建
checkpoint = load_checkpoint(CKPT)
cfg = checkpoint["config"]
model = GPTModelV5(cfg).eval()
model.load_state_dict(checkpoint["model_state_dict"])

print("meta:", checkpoint["meta"])
print("has_optimizer:", "optimizer_state_dict" in checkpoint)
print("mtp_enabled:", cfg.get("mtp_enabled"), "n_layers:", cfg.get("n_layers"))

prompt = torch.tensor([[1, 2, 3]])      # 训练序列的前缀
max_new_tokens = 5                     # 期望接着背出 4, 5, 6, 7, 8

baseline = generate(
    model,
    prompt.clone(),
    max_new_tokens=max_new_tokens,
    context_size=cfg["context_length"],
    temperature=0.0,
)
actual, stats = generate_with_mtp(
    model,
    prompt.clone(),
    max_new_tokens=max_new_tokens,
    return_stats=True,
)

print("baseline:", baseline.tolist())
print("mtp     :", actual.tolist())
print("stats   :", stats)

assert torch.equal(actual, baseline)

print(
    f"acceptance_rate={stats['accepted'] / stats['rounds']:.3f}",
    f"tokens_per_round={max_new_tokens / stats['rounds']:.3f}",
)