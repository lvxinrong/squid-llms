import torch

def moe_router_stats(router_logits, top_k_indices):
    if router_logits.ndim != 3:
        raise ValueError("router_logits 必须是 [B, T, E]")
    if top_k_indices.ndim != 3:
        raise ValueError("top_k_indices 必须是 [B, T, K]")
    if router_logits.shape[:2] != top_k_indices.shape[:2]:
        raise ValueError("router_logits 与 top_k_indices 的 B/T 必须一致")

    batch_size, num_tokens, num_experts = router_logits.shape
    top_k = top_k_indices.shape[-1]

    router_probs = torch.softmax(router_logits.float(), dim = -1)

    flat_indices = top_k_indices.reshape(-1)

    assignment_counts = torch.bincount(
        flat_indices,
        minlength=num_experts,
    )
    # 这里的 assignment_fractions 是实际 Top-K 分配比例，mean_router_probs 是 Router 对全部 Expert 的平均概率。辅助损失只需要对 mean_router_probs 保留梯度，离散的专家编号不需要梯度。
    assignment_fractions = (
            assignment_counts.float()
            / (batch_size * num_tokens * top_k)
    )

    return {
        "assignment_counts": assignment_counts,
        "assignment_fractions": assignment_fractions,
        "mean_router_probs": router_probs.mean(dim=(0, 1)),
    }


def moe_load_balancing_loss(router_logits, top_k_indices):
    stats = moe_router_stats(
        router_logits,
        top_k_indices,
    )
    num_experts = router_logits.shape[-1]

    return num_experts * (
        stats["assignment_fractions"]
        * stats["mean_router_probs"]
    ).sum()
