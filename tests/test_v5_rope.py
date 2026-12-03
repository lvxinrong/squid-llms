import pytest
import torch

from squid.model.v5_forge.rope import (
    apply_rope,
    compute_cos_sin,
    compute_inv_freq,
)


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError):
        compute_inv_freq(3)


def test_rope_zero_position_keeps_input():
    x = torch.tensor([[[[1.0, 2.0]]]])
    inv_freq = compute_inv_freq(2)
    cos, sin = compute_cos_sin(
        torch.tensor([0]),
        inv_freq,
    )

    output = apply_rope(x, cos, sin)

    torch.testing.assert_close(output, x)


def test_rope_quarter_turn_rotates_two_dimensions():
    x = torch.tensor([[[[1.0, 2.0]]]])
    inv_freq = compute_inv_freq(2)
    cos, sin = compute_cos_sin(
        torch.tensor([torch.pi / 2]),
        inv_freq,
    )

    output = apply_rope(x, cos, sin)

    torch.testing.assert_close(
        output,
        torch.tensor([[[[-2.0, 1.0]]]]),
        atol=1e-6,
        rtol=0.0,
    )


def test_rope_supports_batched_heads():
    torch.manual_seed(123)
    x = torch.randn(2, 3, 4, 8)
    inv_freq = compute_inv_freq(8)
    cos, sin = compute_cos_sin(
        torch.arange(4),
        inv_freq,
    )

    output = apply_rope(x, cos, sin)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()
