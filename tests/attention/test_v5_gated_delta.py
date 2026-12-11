import torch

from squid.model.v5_forge.attention.gated_delta import (
    gated_delta_recurrent,
)
import torch.nn.functional as F
from squid.model.v5_forge.attention.gated_delta import (
    V5GatedDeltaAttention,
)
from squid.model.v5_forge.gpt import GPTModelV5
from squid.checkpoints.store import (
    load_checkpoint,
    save_checkpoint,
)



def test_delta_rule_updates_target_direction_only():
    q = k = torch.tensor(
        [[
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ]],
        dtype=torch.float64,
    ).unsqueeze(1)
    v = torch.tensor(
        [[
            [10.0, 100.0],
            [20.0, 200.0],
            [30.0, 300.0],
        ]],
        dtype=torch.float64,
    ).unsqueeze(1)

    alpha = torch.ones(1, 1, 3, dtype=torch.float64)
    beta = torch.ones(1, 1, 3, dtype=torch.float64)

    output, S = gated_delta_recurrent(
        q,
        k,
        v,
        alpha,
        beta,
    )

    expected_output = torch.tensor(
        [[
            [10.0, 100.0],
            [20.0, 200.0],
            [30.0, 300.0],
        ]],
        dtype=torch.float64,
    ).unsqueeze(1)
    expected_state = torch.tensor(
        [[30.0, 300.0], [20.0, 200.0]],
        dtype=torch.float64,
    ).unsqueeze(0).unsqueeze(0)

    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(S, expected_state)


def test_gated_delta_decays_before_delta_correction():
    # 先准备一份非零旧状态
    past_state = torch.tensor(
        [[20.0, 200.0], [40.0, 400.0]],
        dtype=torch.float64,
    ).unsqueeze(0).unsqueeze(0)

    q = k = torch.tensor(
        [[1.0, 0.0]],
        dtype=torch.float64,
    ).unsqueeze(1).unsqueeze(1)
    v = torch.tensor(
        [[5.0, 50.0]],
        dtype=torch.float64,
    ).unsqueeze(1).unsqueeze(1)

    alpha = torch.full(
        (1, 1, 1),
        0.5,
        dtype=torch.float64,
    )
    beta = torch.full(
        (1, 1, 1),
        0.5,
        dtype=torch.float64,
    )

    output, S = gated_delta_recurrent(
        q,
        k,
        v,
        alpha,
        beta,
        past_state=past_state,
    )

    # S_decay = [[10,100],[20,200]]
    # p = [10,100]
    # error = [-5,-50]
    # S_new = [[7.5,75],[20,200]]
    expected_state = torch.tensor(
        [[7.5, 75.0], [20.0, 200.0]],
        dtype=torch.float64,
    ).unsqueeze(0).unsqueeze(0)

    torch.testing.assert_close(S, expected_state)
    torch.testing.assert_close(
        output,
        torch.tensor(
            [[7.5, 75.0]],
            dtype=torch.float64,
        ).unsqueeze(0).unsqueeze(0),
    )


def make_random_qkv_gates():
    torch.manual_seed(0)
    q = torch.randn(2, 3, 4, 5, dtype=torch.float64)
    k = torch.randn(2, 3, 4, 5, dtype=torch.float64)
    v = torch.randn(2, 3, 4, 6, dtype=torch.float64)
    alpha = torch.rand(2, 3, 4, dtype=torch.float64)
    beta = torch.rand(2, 3, 4, dtype=torch.float64)
    return q, k, v, alpha, beta


def test_gated_delta_incremental_matches_full():
    q, k, v, alpha, beta = make_random_qkv_gates()

    full_output, full_state = gated_delta_recurrent(
        q,
        k,
        v,
        alpha,
        beta,
    )

    incremental_outputs = []
    past_state = None

    for index in range(q.shape[2]):
        output, past_state = gated_delta_recurrent(
            q[:, :, index:index + 1],
            k[:, :, index:index + 1],
            v[:, :, index:index + 1],
            alpha[:, :, index:index + 1],
            beta[:, :, index:index + 1],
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
    torch.testing.assert_close(
        full_state,
        past_state,
        rtol=1e-9,
        atol=1e-9,
    )


def test_gated_delta_gate_boundaries():
    q, k, v, alpha, beta = make_random_qkv_gates()

    q = q[:, :, :1]
    k = k[:, :, :1]
    v = v[:, :, :1]
    alpha = alpha[:, :, :1]
    beta = beta[:, :, :1]

    past_state = torch.randn(
        2,
        3,
        5,
        6,
        dtype=torch.float64,
    )

    # beta = 0：只衰减，不写入新内容
    _, S_beta_zero = gated_delta_recurrent(
        q,
        k,
        v,
        alpha,
        torch.zeros_like(beta),
        past_state=past_state,
    )

    expected_decay = (
        alpha[:, :, 0].view(2, 3, 1, 1)
        * past_state
    )
    torch.testing.assert_close(
        S_beta_zero,
        expected_decay,
    )

    # alpha = 0：旧状态清空，p = 0，error = v
    _, S_alpha_zero = gated_delta_recurrent(
        q,
        k,
        v,
        torch.zeros_like(alpha),
        beta,
        past_state=past_state,
    )

    normalized_k = F.normalize(k, dim=-1)
    expected_write = (
        beta[:, :, 0].view(2, 3, 1, 1)
        * normalized_k[:, :, 0].unsqueeze(-1)
        * v[:, :, 0].unsqueeze(-2)
    )
    torch.testing.assert_close(
        S_alpha_zero,
        expected_write,
    )


def make_gated_delta_attention():
    return V5GatedDeltaAttention({
        "emb_dim": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "attention_bias": False,
    }).eval()


def test_v5_gated_delta_output_and_state_shapes():
    model = make_gated_delta_attention()
    x = torch.randn(2, 3, 16)

    output, S = model(x)

    assert output.shape == (2, 3, 16)
    assert S.shape == (2, 4, 4, 4)


def test_v5_gated_delta_future_does_not_change_past():
    model = make_gated_delta_attention()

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


def test_v5_gated_delta_incremental_matches_full():
    torch.manual_seed(123)
    model = make_gated_delta_attention()
    x = torch.randn(1, 4, 16)

    full_output, full_state = model(x)

    incremental_outputs = []
    past_state = None

    for index in range(x.shape[1]):
        output, past_state = model(
            x[:, index:index + 1],
            past_kv=past_state,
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
    torch.testing.assert_close(
        full_state,
        past_state,
        rtol=1e-5,
        atol=1e-6,
    )


def test_v5_gpt_gated_delta_incremental_matches_full():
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
        "attention_type": "gated_delta",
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

    for S_full, S_inc in zip(full_cache, past_kv):
        assert S_full.shape == (1, 4, 4, 4)
        torch.testing.assert_close(
            S_full,
            S_inc,
            rtol=1e-5,
            atol=1e-6,
        )


def test_v5_gated_delta_checkpoint_roundtrip(tmp_path):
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
        "attention_type": "gated_delta",
        "drop_rate": 0.0,
    }

    model = GPTModelV5(cfg).eval()
    input_ids = torch.randint(0, 32, (1, 5))

    with torch.no_grad():
        before, before_cache = model(
            input_ids,
            use_cache=True,
        )

    path = tmp_path / "gated_delta.pt"
    save_checkpoint(
        path,
        model,
        cfg,
        purpose="Gated DeltaNet checkpoint roundtrip",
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

    assert checkpoint["config"]["attention_type"] == "gated_delta"
    torch.testing.assert_close(before, after)

    for S_before, S_after in zip(before_cache, after_cache):
        torch.testing.assert_close(S_before, S_after)



def test_gated_delta_chunked_backward_matches_full():
    q, k, v, alpha, beta = make_random_qkv_gates()
    v.requires_grad_(True)

    # 一次处理完整序列，只对最后位置计算 Loss
    full_output, _ = gated_delta_recurrent(
        q,
        k,
        v,
        alpha,
        beta,
    )
    full_loss = full_output[:, :, -1].square().mean()
    full_loss.backward()
    full_v_grad = v.grad.clone()

    # 用一份新的 Value，分块处理相同输入
    v_chunked = v.detach().clone().requires_grad_(True)

    incremental_outputs = []
    past_state = None

    for index in range(q.shape[2]):
        output, past_state = gated_delta_recurrent(
            q[:, :, index:index + 1],
            k[:, :, index:index + 1],
            v_chunked[:, :, index:index + 1],
            alpha[:, :, index:index + 1],
            beta[:, :, index:index + 1],
            past_state=past_state,
        )
        incremental_outputs.append(output)

    incremental_output = torch.cat(
        incremental_outputs,
        dim=2,
    )
    incremental_loss = incremental_output[:, :, -1].square().mean()
    incremental_loss.backward()

    # 前向输出仍应一致
    torch.testing.assert_close(
        full_output,
        incremental_output,
        rtol=1e-9,
        atol=1e-9,
    )

    # 早期 Token 的 Value 梯度必须存在且非零
    assert v_chunked.grad is not None
    assert v_chunked.grad[:, :, :2].abs().sum() > 0

    # 全量与分块的 Value 梯度应一致
    torch.testing.assert_close(
        full_v_grad,
        v_chunked.grad,
        rtol=1e-9,
        atol=1e-9,
    )

