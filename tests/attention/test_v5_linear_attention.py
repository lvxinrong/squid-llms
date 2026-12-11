import torch

from squid.model.v5_forge.attention.linear_attention import (
    linear_attention_direct,
    linear_attention_recurrent,
)
from squid.model.v5_forge.attention.linear_attention import (
    V5LinearAttention,
)
from squid.model.v5_forge.gpt import GPTModelV5
from squid.checkpoints.store import (
    load_checkpoint,
    save_checkpoint,
)


def make_qkv():
    torch.manual_seed(0)
    q = torch.randn(2, 3, 5, 4, dtype=torch.float64)
    k = torch.randn(2, 3, 5, 4, dtype=torch.float64)
    v = torch.randn(2, 3, 5, 6, dtype=torch.float64)
    return q, k, v


def test_linear_attention_direct_matches_recurrent():
    q, k, v = make_qkv()

    direct = linear_attention_direct(q, k, v)
    recurrent, (S, z) = linear_attention_recurrent(q, k, v)

    assert direct.shape == (2, 3, 5, 6)
    assert recurrent.shape == (2, 3, 5, 6)

    # 状态尺寸与 T=5 无关
    assert S.shape == (2, 3, 4, 6)
    assert z.shape == (2, 3, 4)

    torch.testing.assert_close(
        direct,
        recurrent,
        rtol=1e-9,
        atol=1e-9,
    )


def test_linear_attention_future_does_not_change_past():
    q, k, v = make_qkv()

    k_changed = k.clone()
    v_changed = v.clone()
    k_changed[:, :, 4] = 100.0
    v_changed[:, :, 4] = 100.0

    baseline, _ = linear_attention_recurrent(q, k, v)
    changed, _ = linear_attention_recurrent(
        q,
        k_changed,
        v_changed,
    )

    torch.testing.assert_close(
        baseline[:, :, :4],
        changed[:, :, :4],
        rtol=1e-9,
        atol=1e-9,
    )


def test_linear_attention_incremental_decode_matches_full():
    q, k, v = make_qkv()

    full_output, full_state = linear_attention_recurrent(
        q,
        k,
        v,
    )

    incremental_outputs = []
    past_state = None

    for index in range(q.shape[2]):
        output, past_state = linear_attention_recurrent(
            q[:, :, index:index + 1],
            k[:, :, index:index + 1],
            v[:, :, index:index + 1],
            past_state=past_state,
        )
        incremental_outputs.append(output)

    incremental_output = torch.cat(
        incremental_outputs,
        dim=2,
    )

    torch.testing.assert_close(
        full_output,
        incremental_output,
        rtol=1e-9,
        atol=1e-9,
    )

    # 最终状态也必须一致，不只是输出碰巧一致
    torch.testing.assert_close(
        full_state[0],
        past_state[0],
        rtol=1e-9,
        atol=1e-9,
    )
    torch.testing.assert_close(
        full_state[1],
        past_state[1],
        rtol=1e-9,
        atol=1e-9,
    )


def make_linear_attention():
    return V5LinearAttention({
        "emb_dim": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "context_length": 8,
        "attention_bias": False,
        "eps": 1e-6,
        "rope_theta": 10000.0,
    }).eval()


def test_v5_linear_attention_output_and_state_shapes():
    model = make_linear_attention()
    x = torch.randn(2, 3, 16)

    output, (S, z, position) = model(x)

    assert output.shape == (2, 3, 16)
    assert S.shape == (2, 4, 4, 4)
    assert z.shape == (2, 4, 4)
    assert position == 3


def test_v5_linear_attention_future_does_not_change_past():
    model = make_linear_attention()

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


def test_v5_linear_attention_incremental_matches_full():
    torch.manual_seed(123)
    model = make_linear_attention()
    x = torch.randn(1, 4, 16)

    full_output, full_cache = model(x)

    incremental_outputs = []
    past_kv = None

    for index in range(x.shape[1]):
        # 故意不传 position_offset，验证 Cache 自己能推进位置
        output, past_kv = model(
            x[:, index:index + 1],
            past_kv=past_kv,
        )
        incremental_outputs.append(output)

    incremental_output = torch.cat(
        incremental_outputs,
        dim=1,
    )

    torch.testing.assert_close(
        full_output,
        incremental_output,
        rtol=1e-5,
        atol=1e-6,
    )

    S_full, z_full, position_full = full_cache
    S_inc, z_inc, position_inc = past_kv

    torch.testing.assert_close(S_full, S_inc, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(z_full, z_inc, rtol=1e-5, atol=1e-6)
    assert position_full == position_inc == 4


def test_v5_gpt_linear_incremental_matches_full():
    torch.manual_seed(123)

    model = GPTModelV5({
        "vocab_size": 32,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "ffn_type": "dense",
        "attention_type": "linear",
        "drop_rate": 0.0,
    }).eval()

    input_ids = torch.randint(0, 32, (1, 5))

    full_logits, full_cache = model(
        input_ids,
        use_cache=True,
    )

    incremental_logits = []
    past_kv = None

    for index in range(input_ids.shape[1]):
        logits, past_kv = model(
            input_ids[:, index:index + 1],
            past_kv=past_kv,
            use_cache=True,
        )
        incremental_logits.append(logits)

    incremental_logits = torch.cat(
        incremental_logits,
        dim=1,
    )

    assert full_logits.shape == (1, 5, 32)
    assert len(full_cache) == 2

    torch.testing.assert_close(
        full_logits,
        incremental_logits,
        rtol=1e-5,
        atol=1e-6,
    )

    for (S_full, z_full, position_full), (S_inc, z_inc, position_inc) in zip(
        full_cache,
        past_kv,
    ):
        torch.testing.assert_close(
            S_full,
            S_inc,
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            z_full,
            z_inc,
            rtol=1e-5,
            atol=1e-6,
        )
        assert position_full == position_inc == 5

def test_v5_linear_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(321)

    cfg = {
        "vocab_size": 32,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "ffn_type": "dense",
        "attention_type": "linear",
        "drop_rate": 0.0,
    }

    model = GPTModelV5(cfg).eval()
    input_ids = torch.randint(0, 32, (1, 5))

    with torch.no_grad():
        before, before_cache = model(
            input_ids,
            use_cache=True,
        )

    path = tmp_path / "linear_attention.pt"
    save_checkpoint(
        path,
        model,
        cfg,
        purpose="Linear Attention checkpoint roundtrip",
    )

    checkpoint = load_checkpoint(path)
    restored = GPTModelV5(checkpoint["config"])
    restored.load_state_dict(
        checkpoint["model_state_dict"],
    )
    restored.eval()

    with torch.no_grad():
        after, after_cache = restored(
            input_ids,
            use_cache=True,
        )

    assert checkpoint["config"]["attention_type"] == "linear"

    torch.testing.assert_close(before, after)

    for (S_before, z_before, position_before), (
        S_after,
        z_after,
        position_after,
    ) in zip(before_cache, after_cache):
        torch.testing.assert_close(S_before, S_after)
        torch.testing.assert_close(z_before, z_after)
        assert position_before == position_after == 5
