import torch
from torch import nn
from squid.model.v5_forge.attention.mla import MLAKVProjector
from squid.model.v5_forge.attention.mla_attention import V5MLAAttention


def make_projector():
    cfg = {
        "emb_dim": 16,
        "n_heads": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
        "rope_theta": 10000.0,
    }
    return MLAKVProjector(cfg).eval()


def test_mla_projector_shapes():
    model = make_projector()
    x = torch.randn(2, 3, 16)

    output = model(x)

    assert output["latent_kv"].shape == (2, 1, 3, 4)
    assert output["k_nope"].shape == (2, 4, 3, 2)
    assert output["values"].shape == (2, 4, 3, 4)
    assert output["k_rope"].shape == (2, 1, 3, 2)


def test_mla_position_offset_only_changes_rope_branch():
    model = make_projector()
    x = torch.randn(1, 3, 16)

    first = model(x, position_offset=0)
    shifted = model(x, position_offset=5)

    torch.testing.assert_close(
        first["latent_kv"],
        shifted["latent_kv"],
    )
    torch.testing.assert_close(
        first["k_nope"],
        shifted["k_nope"],
    )
    torch.testing.assert_close(
        first["values"],
        shifted["values"],
    )

    assert not torch.allclose(
        first["k_rope"],
        shifted["k_rope"],
    )


def test_mla_incremental_cache_matches_full_projection():
    torch.manual_seed(123)
    model = make_projector()
    x = torch.randn(1, 4, 16)

    full = model(x)
    prefix = model(x[:, :2])
    suffix = model(
        x[:, 2:],
        position_offset=2,
    )

    for key in (
        "latent_kv",
        "k_nope",
        "values",
        "k_rope",
    ):
        incremental = torch.cat(
            [prefix[key], suffix[key]],
            dim=2,
        )
        torch.testing.assert_close(
            incremental,
            full[key],
        )


def make_mla_attention():
    cfg = {
        "emb_dim": 16,
        "n_heads": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
        "rope_theta": 10000.0,
        "context_length": 8,
        "attention_bias": False,
    }
    return V5MLAAttention(cfg).eval()


def test_v5_mla_attention_output_and_latent_cache_shapes():
    model = make_mla_attention()
    x = torch.randn(2, 3, 16)

    output, (latent_kv, k_rope) = model(x)

    assert output.shape == (2, 3, 16)
    assert latent_kv.shape == (2, 1, 3, 4)
    assert k_rope.shape == (2, 1, 3, 2)


def test_v5_mla_future_tokens_do_not_change_past():
    model = make_mla_attention()
    first = torch.randn(1, 3, 16)
    second = first.clone()
    second[:, 2] = torch.randn(16)

    first_output, _ = model(first)
    second_output, _ = model(second)

    torch.testing.assert_close(
        first_output[:, :2],
        second_output[:, :2],
        rtol=1e-5,
        atol=1e-6,
    )


def test_v5_mla_incremental_decode_matches_full_forward():
    torch.manual_seed(123)
    model = make_mla_attention()
    x = torch.randn(1, 4, 16)

    full_output, full_cache = model(x)

    incremental_outputs = []
    past_kv = None

    for index in range(x.shape[1]):
        output, past_kv = model(
            x[:, index:index + 1],
            past_kv=past_kv,
            position_offset=index,
        )
        incremental_outputs.append(output)

    incremental_output = torch.cat(
        incremental_outputs,
        dim=1,
    )

    torch.testing.assert_close(
        incremental_output,
        full_output,
        rtol=1e-5,
        atol=1e-6,
    )
    assert full_cache[0].shape[2] == x.shape[1]
    assert past_kv[0].shape[2] == x.shape[1]


class FixedQ(nn.Module):
    def forward(self, x):
        batch_size, num_tokens, _ = x.shape
        output = x.new_zeros(
            batch_size,
            num_tokens,
            4 * (2 + 2),
        )
        output[..., 2:] = 1.0
        return output


class FixedKRoPE(nn.Module):
    def forward(self, x):
        # 保持 batch 和 seq_len 不变，只把最后一维变成 qk_rope_head_dim (2)
        batch_size, seq_len, _ = x.shape
        return torch.ones(
            batch_size, seq_len, 2,
            device=x.device,
            dtype=x.dtype
        )


def test_v5_mla_position_branch_is_invariant_to_common_shift():
    model = make_mla_attention()
    model.q_proj = FixedQ()
    model.projector.k_rope_proj = FixedKRoPE()

    x = torch.randn(1, 3, 16)

    first, _ = model(
        x,
        position_offset=0,
    )
    shifted, _ = model(
        x,
        position_offset=17,
    )

    torch.testing.assert_close(
        first,
        shifted,
        rtol=1e-5,
        atol=1e-6,
    )

