import torch

from squid.model.v5_forge.moe.moe_metrics import (
    moe_load_balancing_loss,
    moe_router_stats,
)


def test_moe_metrics_uniform_routing_has_unit_loss():
    router_logits = torch.zeros(1, 4, 4)
    topk_indices = torch.tensor([[
        [0, 1],
        [0, 1],
        [2, 3],
        [2, 3],
    ]])

    stats = moe_router_stats(
        router_logits,
        topk_indices,
    )

    torch.testing.assert_close(
        stats["assignment_counts"],
        torch.tensor([2, 2, 2, 2]),
    )
    torch.testing.assert_close(
        stats["assignment_fractions"],
        torch.full((4,), 0.25),
    )
    torch.testing.assert_close(
        stats["mean_router_probs"],
        torch.full((4,), 0.25),
    )

    loss = moe_load_balancing_loss(
        router_logits,
        topk_indices,
    )
    torch.testing.assert_close(
        loss,
        torch.tensor(1.0),
    )


def test_moe_metrics_collapsed_routing_has_larger_loss():
    router_logits = torch.tensor([[[100.0, 0.0, 0.0, 0.0]]])
    router_logits = router_logits.repeat(1, 4, 1)
    topk_indices = torch.zeros(
        1,
        4,
        1,
        dtype=torch.long,
    )

    loss = moe_load_balancing_loss(
        router_logits,
        topk_indices,
    )

    assert loss.item() > 3.9


def test_moe_load_balancing_loss_backpropagates_to_router():
    torch.manual_seed(123)
    router_logits = torch.randn(
        2,
        3,
        4,
        requires_grad=True,
    )
    topk_indices = router_logits.topk(2, dim=-1).indices

    loss = moe_load_balancing_loss(
        router_logits,
        topk_indices,
    )
    loss.backward()

    assert router_logits.grad is not None
    assert torch.isfinite(router_logits.grad).all()
    assert router_logits.grad.abs().sum() > 0
