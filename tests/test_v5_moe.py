import pytest
import torch
from torch import nn

from squid.model.v5_forge import MiniMoEFFN

class ConstantExpert(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


class FixedRouter(nn.Module):
    def forward(self, x):
        return x.new_tensor([[[0.0, 1.0, 3.0, 2.0]]])


def test_v5_moe_output_shape_and_weight_normalization():
    torch.manual_seed(123)
    model = MiniMoEFFN(
        emb_dim=8,
        ffn_dim=16,
        num_experts=4,
        top_k=2,
    )
    x = torch.randn(2, 3, 8)

    output = model(x)
    logits = model.router(x)
    topk_logits, topk_indices = torch.topk(
        logits,
        2,
        dim=-1,
    )
    topk_weights = torch.softmax(topk_logits, dim=-1)

    assert output.shape == (2, 3, 8)
    assert topk_indices.shape == (2, 3, 2)
    assert topk_weights.shape == (2, 3, 2)
    assert torch.allclose(
        topk_weights.sum(dim=-1),
        torch.ones(2, 3),
        atol=1e-6,
        rtol=0.0,
    )


def test_v5_moe_selects_topk_and_merges_with_shared_expert():
    model = MiniMoEFFN(
        emb_dim=2,
        ffn_dim=4,
        num_experts=4,
        top_k=2,
    )

    model.router = FixedRouter()
    model.experts = nn.ModuleList([
        ConstantExpert(10.0),
        ConstantExpert(20.0),
        ConstantExpert(30.0),
        ConstantExpert(40.0),
    ])
    model.shared_expert = ConstantExpert(5.0)

    x = torch.ones(1, 1, 2)
    output = model(x)

    weights = torch.softmax(
        torch.tensor([3.0, 2.0]),
        dim=0,
    )
    expected = (
        5.0
        + weights[0] * 30.0
        + weights[1] * 40.0
    )

    torch.testing.assert_close(
        output,
        torch.full_like(output, expected),
    )


def test_v5_moe_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        MiniMoEFFN(8, 16, num_experts=4, top_k=0)

    with pytest.raises(ValueError):
        MiniMoEFFN(8, 16, num_experts=4, top_k=5)
