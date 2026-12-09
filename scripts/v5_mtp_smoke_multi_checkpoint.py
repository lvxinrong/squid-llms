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

def compute_losses(ids):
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

    return task_loss, mtp_loss, aux_loss

def evaluate(sequences):
    model.eval()
    task_values = []
    mtp_values = []

    with torch.no_grad():
        for ids in sequences:
            logits, mtp_logits, _ = model.forward_train(ids)

            task_loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, vocab),
                ids[:, 1:].reshape(-1),
            )
            mtp_loss = F.cross_entropy(
                mtp_logits.reshape(-1, vocab),
                ids[:, 2:].reshape(-1),
            )

            task_values.append(task_loss.item())
            mtp_values.append(mtp_loss.item())

    return {
        "task": sum(task_values) / len(task_values),
        "mtp": sum(mtp_values) / len(mtp_values),
    }


def make_sequence(start):
    return torch.arange(
        start,
        start + 8,
        dtype=torch.long,
    ).unsqueeze(0)


heldout_starts = {15, 20, 30, 40, 50}

train_starts = [
    start
    for start in range(1, 57)
    if start not in heldout_starts
]

train_sequences = [
    make_sequence(start)
    for start in train_starts
]

validation_sequences = [
    make_sequence(15),
    make_sequence(40),
]



vocab = cfg["vocab_size"]

task_losses = []
mtp_losses = []

for step in range(1000):
    ids = train_sequences[step % len(train_sequences)]

    optimizer.zero_grad(set_to_none=True)
    task_loss, mtp_loss, aux_loss = compute_losses(ids)

    total_loss = task_loss + 0.1 * mtp_loss + 0.01 * aux_loss
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    task_losses.append(task_loss.item())
    mtp_losses.append(mtp_loss.item())

    if (step + 1) % 100 == 0:
        validation_metrics = evaluate(validation_sequences)
        print(
            f"step={step + 1}",
            f"sequence_start={ids[0, 0].item()}",
            f"task={task_loss.item():.6f}",
            f"mtp={mtp_loss.item():.6f}",
            f"aux={aux_loss.item():.6f}",
            f"total={total_loss.item():.6f}",
            f"validation={validation_metrics}",
        )


path = Path("data/model_pth/v5_forge/mtp_smoke_starts_1k.pt")
path.parent.mkdir(parents=True, exist_ok=True)

validation_metrics = evaluate(validation_sequences)
print("validation:", validation_metrics)


save_checkpoint(
    path,
    model,
    cfg,
    optimizer=optimizer,
    steps=1000,
    data="increasing sequences with length=8",
    train_start_values=train_starts,
    validation_start_values=[15, 40],
    probe_start_values=[20, 30, 50],
    task_loss=task_losses[-1],
    mtp_loss=mtp_losses[-1],
    validation_task_loss=validation_metrics["task"],
    validation_mtp_loss=validation_metrics["mtp"],
)

print("saved:", path)