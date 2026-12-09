"""V5-C3 第一步：跑 50 步 MTP smoke 训练，把权重存成 checkpoint。

训练数据沿用 smoke 的单条 8 token 序列 —— 权重是"背下来的"，
所以后面测出来的接受率只在这条序列的前缀上有意义。
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from squid.checkpoints.store import save_checkpoint
from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe.moe_metrics import moe_load_balancing_loss

cfg = {
    "vocab_size": 64,
    "emb_dim": 16,
    "ffn_dim": 32,
    "n_heads": 4,
    "n_kv_heads": 2,
    "head_dim": 4,
    "num_experts": 4,
    "top_k": 2,
    "n_layers": 2,            # 显式写死，别落到默认 28 层
    "context_length": 32,     # 比 smoke 的 8 大，给后面 decode 留位置
    "drop_rate": 0.0,
    "tie_word_embeddings": True,
    "mtp_enabled": True,
}

torch.manual_seed(123)
model = GPTModelV5(cfg).train()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
vocab = cfg["vocab_size"]

task_losses = []
mtp_losses = []

for step in range(50):
    optimizer.zero_grad(set_to_none=True)
    logits, mtp_logits, router_infos = model.forward_train(ids)

    task_loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, vocab),
        ids[:, 1:].reshape(-1),
    )
    mtp_loss = F.cross_entropy(
        mtp_logits.reshape(-1, vocab),
        ids[:, 2:].reshape(-1),
    )
    aux_loss = torch.stack([
        moe_load_balancing_loss(
            info["router_logits"],
            info["top_k_indices"],
        )
        for info in router_infos
    ]).mean()

    total_loss = task_loss + 0.1 * mtp_loss + 0.01 * aux_loss
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    task_losses.append(task_loss.item())
    mtp_losses.append(mtp_loss.item())
    if (step + 1) % 10 == 0:
        print(
            f"step={step + 1}",
            f"task={task_loss.item():.6f}",
            f"mtp={mtp_loss.item():.6f}",
            f"aux={aux_loss.item():.6f}",
            f"total={total_loss.item():.6f}",
        )

path = Path("data/model_pth/v5_forge/mtp_smoke.pt")
path.parent.mkdir(parents=True, exist_ok=True)   # save_checkpoint 不建目录
save_checkpoint(
    path,
    model,
    cfg,
    optimizer=optimizer,
    steps=50,
    data="single sequence [[1, 2, 3, 4, 5, 6, 7, 8]]",
    task_loss=task_losses[-1],
    mtp_loss=mtp_losses[-1],
)
print("saved:", path)