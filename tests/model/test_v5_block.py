import torch
from torch import nn

from squid.model.v5_forge.block import V5TransformerBlock
from squid.model.v5_forge.moe.moe_sparse import SparseMiniMoEFFN
from squid.model.v5_forge.attention.attention import V5Attention



class RecordingAttention(nn.Module):
    def forward(
        self,
        x,
        past_kv=None,
        position_offset=None,
    ):
        self.received_past_kv = past_kv
        self.received_position_offset = position_offset
        return x, past_kv


def test_v5_block_forwards_attention_state():
    attention = RecordingAttention()
    ffn = SparseMiniMoEFFN(
        {
            "emb_dim": 8,
            "ffn_dim": 16,
            "num_experts": 4,
            "top_k": 2,
            "ffn_bias": False,
        }
    )
    cfg = {
        "emb_dim": 8,
        "eps": 1e-6,
        "drop_rate": 0.0,
    }

    block = V5TransformerBlock(
        cfg,
        attention=attention,
        ffn=ffn,
    )

    x = torch.randn(2, 3, 8)
    past_kv = (
        torch.randn(1),
        torch.randn(1),
    )

    output, present_kv = block(
        x,
        past_kv=past_kv,
        position_offset=7,
    )

    assert output.shape == x.shape
    assert attention.received_past_kv is past_kv
    assert attention.received_position_offset == 7
    assert present_kv is past_kv


def test_v5_block_matches_manual_residual_path():
    torch.manual_seed(123)
    attention = RecordingAttention()
    ffn = SparseMiniMoEFFN(
        {
            "emb_dim": 8,
            "ffn_dim": 16,
            "num_experts": 4,
            "top_k": 2,
            "ffn_bias": False,
        }
    )
    cfg = {
        "emb_dim": 8,
        "eps": 1e-6,
        "drop_rate": 0.0,
    }

    block = V5TransformerBlock(
        cfg,
        attention=attention,
        ffn=ffn,
    )
    x = torch.randn(2, 3, 8)

    with torch.no_grad():
        attention_input = block.norm1(x)
        attention_output, _ = block.att(attention_input)

        expected = x + block.drop_shortcut(attention_output)
        expected = expected + block.drop_shortcut(
            block.ffn(block.norm2(expected))
        )

        actual, _ = block(x)

    torch.testing.assert_close(actual, expected)


def make_real_v5_block():
    cfg = {
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "num_experts": 4,
        "top_k": 2,
        "context_length": 8,
        "attention_bias": False,
        "ffn_bias": False,
        "eps": 1e-6,
        "rope_theta": 10000.0,
        "drop_rate": 0.0,
    }

    attention = V5Attention(cfg)
    ffn = SparseMiniMoEFFN(cfg)

    return V5TransformerBlock(
        cfg,
        attention=attention,
        ffn=ffn,
    ).eval()


def test_v5_block_real_attention_incremental_decode_matches_full():
    torch.manual_seed(123)
    block = make_real_v5_block()
    x = torch.randn(1, 4, 16)

    full_output, full_cache = block(x)

    incremental_outputs = []
    past_kv = None

    for index in range(x.shape[1]):
        output, past_kv = block(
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

