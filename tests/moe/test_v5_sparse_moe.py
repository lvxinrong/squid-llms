import torch
from torch import nn

from squid.model.v5_forge.moe.moe import MiniMoEFFN
from squid.model.v5_forge.moe.moe_sparse import SparseMiniMoEFFN


class FixedRouter(nn.Module):
    def forward(self, x):
        logits = x.new_zeros(*x.shape[:-1], 4)
        logits[..., 2] = 3.0
        logits[..., 3] = 2.0
        return logits


class CountingExpert(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0
        self.tokens = 0

    def forward(self, x):
        self.calls += 1
        self.tokens += x.shape[0]
        return self.inner(x)


def test_sparse_matches_dense_semantics():
    torch.manual_seed(123)
    dense = MiniMoEFFN(8, 16, num_experts=4, top_k=2)
    sparse = SparseMiniMoEFFN({
        "emb_dim": 8,
        "ffn_dim": 16,
        "num_experts": 4,
        "top_k": 2,
        "ffn_bias": False,
    })
    sparse.load_state_dict(dense.state_dict())

    x = torch.randn(2, 3, 8)

    torch.testing.assert_close(
        dense(x),
        sparse(x),
        rtol=1e-5,
        atol=1e-6,
    )


def test_sparse_skips_unselected_experts():
    torch.manual_seed(123)
    dense = MiniMoEFFN(8, 16, num_experts=4, top_k=2)
    sparse = SparseMiniMoEFFN({
        "emb_dim": 8,
        "ffn_dim": 16,
        "num_experts": 4,
        "top_k": 2,
        "ffn_bias": False,
    })
    sparse.load_state_dict(dense.state_dict())

    dense.router = FixedRouter()
    sparse.router = FixedRouter()

    sparse.experts = nn.ModuleList([
        CountingExpert(expert)
        for expert in sparse.experts
    ])

    x = torch.randn(2, 3, 8)

    torch.testing.assert_close(
        dense(x),
        sparse(x),
        rtol=1e-5,
        atol=1e-6,
    )

    assert sparse.experts[0].calls == 0
    assert sparse.experts[1].calls == 0

    assert sparse.experts[2].calls == 1
    assert sparse.experts[3].calls == 1

    assert sparse.experts[2].tokens == 6
    assert sparse.experts[3].tokens == 6


def test_sparse_backward_produces_finite_gradients():
    torch.manual_seed(123)
    model = SparseMiniMoEFFN({
        "emb_dim": 8,
        "ffn_dim": 16,
        "num_experts": 4,
        "top_k": 2,
        "ffn_bias": False,
    })
    x = torch.randn(2, 3, 8, requires_grad=True)

    output = model(x)
    output.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    assert model.router.weight.grad is not None
    assert torch.isfinite(model.router.weight.grad).all()

    expert_grads = [
        parameter.grad
        for expert in model.experts
        for parameter in expert.parameters()
        if parameter.grad is not None
    ]
    assert expert_grads
    assert all(torch.isfinite(grad).all() for grad in expert_grads)

def test_sparse_matches_dense_gradients():
    torch.manual_seed(123)
    dense = MiniMoEFFN(8, 16, num_experts=4, top_k=2)
    sparse = SparseMiniMoEFFN({
        "emb_dim": 8,
        "ffn_dim": 16,
        "num_experts": 4,
        "top_k": 2,
        "ffn_bias": False,
    })
    sparse.load_state_dict(dense.state_dict())

    x = torch.randn(2, 3, 8)
    dense_input = x.clone().requires_grad_()
    sparse_input = x.clone().requires_grad_()

    dense(dense_input).square().mean().backward()
    sparse(sparse_input).square().mean().backward()

    torch.testing.assert_close(
        dense_input.grad,
        sparse_input.grad,
        rtol=1e-4,
        atol=1e-6,
    )

    torch.testing.assert_close(
        dense.router.weight.grad,
        sparse.router.weight.grad,
        rtol=1e-4,
        atol=1e-6,
    )

    dense_parameters = dict(dense.named_parameters())
    sparse_parameters = dict(sparse.named_parameters())

    assert dense_parameters.keys() == sparse_parameters.keys()

    for name, dense_parameter in dense_parameters.items():
        sparse_parameter = sparse_parameters[name]
        dense_grad = dense_parameter.grad
        sparse_grad = sparse_parameter.grad

        if dense_grad is None or sparse_grad is None:
            assert dense_grad is sparse_grad, name
        else:
            torch.testing.assert_close(
                dense_grad,
                sparse_grad,
                rtol=1e-4,
                atol=1e-6,
                msg=lambda msg: f"{name}: {msg}",
            )


def test_sparse_forward_can_return_router_info():
    model = SparseMiniMoEFFN({
        "emb_dim": 8,
        "ffn_dim": 16,
        "num_experts": 4,
        "top_k": 2,
        "ffn_bias": False,
    }).eval()
    x = torch.randn(2, 3, 8)

    output, router_info = model(
        x,
        return_router_info=True,
    )
    baseline = model(x)

    torch.testing.assert_close(output, baseline)
    assert router_info["router_logits"].shape == (2, 3, 4)
    assert router_info["top_k_indices"].shape == (2, 3, 2)

