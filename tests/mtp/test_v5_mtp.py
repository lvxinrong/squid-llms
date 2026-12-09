import pytest
import torch

from squid.model.v5_forge.gpt import GPTModelV5
import torch.nn.functional as F
from squid.model.v5_forge.moe.moe_metrics import moe_load_balancing_loss
from squid.checkpoints.store import load_checkpoint, save_checkpoint
from squid.generate.engine import generate
from squid.model.v5_forge.mtp.mtp_decode import generate_with_mtp


def make_cfg(**extra):
    cfg = {
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "num_experts": 4,
        "top_k": 2,
        "context_length": 8,
        "drop_rate": 0.0,
        "tie_word_embeddings": True,
    }
    cfg.update(extra)
    return cfg


def test_mtp_disabled_adds_no_parameters():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg())

    assert model.mtp is None
    assert not any(name.startswith("mtp.") for name, _ in model.named_parameters())
    assert not any(key.startswith("mtp.") for key in model.state_dict())


def test_mtp_enabled_adds_only_mtp_parameters_and_shapes():
    torch.manual_seed(123)
    baseline = GPTModelV5(make_cfg())
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True))

    extra = set(model.state_dict()) - set(baseline.state_dict())
    assert extra
    assert all(key.startswith("mtp.") for key in extra)

    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value)

    ids = torch.tensor([[10, 11, 12, 13]])
    hidden, _, _ = model.forward_features(ids)
    mtp_logits = model.mtp_logits(ids, hidden)
    assert mtp_logits.shape == (1, 2, 64)

    short = torch.tensor([[10, 11]])
    short_hidden, _, _ = model.forward_features(short)
    with pytest.raises(ValueError):
        model.mtp_logits(short, short_hidden)

def test_mtp_rows_only_depend_on_past_inputs():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).eval()

    ids = torch.tensor([[10, 11, 12, 13, 14]])  # T=5 → 3 行：t=0,1,2

    with torch.no_grad():
        hidden, _, _ = model.forward_features(ids)
        base = model.mtp_logits(ids, hidden)
    assert base.shape == (1, 3, 64)

    changed_any = False
    for k in range(2, ids.shape[1]):  # k = 2, 3, 4
        edited = ids.clone()
        edited[0, k] = (edited[0, k] + 1) % 64

        with torch.no_grad():
            edited_hidden, _, _ = model.forward_features(edited)
            out = model.mtp_logits(edited, edited_hidden)

        # 行 t <= k-2 必须完全不变（同时是 MTP 内部 mask 的泄漏探测）
        torch.testing.assert_close(out[:, :k - 1], base[:, :k - 1])

        # 行 t >= k-1 允许变；记录是否真的变过，避免测试变成空断言
        if out[:, k - 1:].numel() > 0 and not torch.allclose(
            out[:, k - 1:], base[:, k - 1:]
        ):
            changed_any = True

    assert changed_any


def test_forward_features_hidden_stays_causal():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg()).eval()

    ids = torch.tensor([[10, 11, 12, 13, 14]])
    with torch.no_grad():
        base_hidden, _, _ = model.forward_features(ids)

    for k in range(ids.shape[1]):
        edited = ids.clone()
        edited[0, k] = (edited[0, k] + 1) % 64
        with torch.no_grad():
            edited_hidden, _, _ = model.forward_features(edited)
        # 位置 t < k 的 hidden 不能看到 ids[k]
        torch.testing.assert_close(
            edited_hidden[:, :k], base_hidden[:, :k]
        )


def test_mtp_minimum_length_gives_single_row():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).eval()

    ids = torch.tensor([[10, 11, 12]])  # T=3 → 只有 t=0 一行，目标 ids[2]
    with torch.no_grad():
        hidden, _, _ = model.forward_features(ids)
        out = model.mtp_logits(ids, hidden)

    assert out.shape == (1, 1, 64)

def test_forward_train_matches_forward_and_mtp_logits():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).eval()
    ids = torch.tensor([[10, 11, 12, 13, 14]])

    with torch.no_grad():
        logits, mtp_logits, router_infos = model.forward_train(ids)
        reference_logits = model(ids)
        hidden, _, _ = model.forward_features(ids)
        reference_mtp = model.mtp_logits(ids, hidden)

    # 主干只跑一次，但结果必须和分别调用完全一致
    torch.testing.assert_close(logits, reference_logits)
    torch.testing.assert_close(mtp_logits, reference_mtp)
    assert len(router_infos) == len(model.trf_block)

    # 关闭 MTP 时同样可用，mtp_logits 为 None
    torch.manual_seed(123)
    plain = GPTModelV5(make_cfg()).eval()
    with torch.no_grad():
        plain_logits, plain_mtp, plain_router_infos = plain.forward_train(ids)
        plain_reference = plain(ids)

    assert plain_mtp is None
    assert len(plain_router_infos) == len(plain.trf_block)
    torch.testing.assert_close(plain_logits, plain_reference)


def test_mtp_loss_alone_reaches_backbone_and_mtp_parameters():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).train()
    ids = torch.tensor([[10, 11, 12, 13, 14]])

    # 只对 mtp_loss backward：验证梯度路径，不混入 task / aux
    _, mtp_logits, _ = model.forward_train(ids)
    mtp_loss = F.cross_entropy(
        mtp_logits.reshape(-1, 64),
        ids[:, 2:].reshape(-1),
    )
    mtp_loss.backward()

    mtp_params = [
        (name, param)
        for name, param in model.named_parameters()
        if name.startswith("mtp.")
    ]
    assert mtp_params
    for name, param in mtp_params:
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name

    # 主干必须有梯度：说明 hidden 没被 detach，MTP 能塑形主干
    for name, param in model.trf_block[0].named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name

    assert model.tok_emb.weight.grad is not None
    assert torch.isfinite(model.tok_emb.weight.grad).all()


def test_mtp_training_smoke_losses_are_finite_and_decrease():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    mtp_losses = []
    for step in range(50):
        optimizer.zero_grad(set_to_none=True)
        logits, mtp_logits, router_infos = model.forward_train(ids)

        task_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            ids[:, 1:].reshape(-1),
        )
        mtp_loss = F.cross_entropy(
            mtp_logits.reshape(-1, 64),
            ids[:, 2:].reshape(-1),
        )
        aux_loss = torch.stack([
            moe_load_balancing_loss(
                info["router_logits"],
                info["top_k_indices"],
            )
            for info in router_infos
        ]).mean()

        total_loss = task_loss + 0.1 * mtp_loss + 0.01 * aux_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        mtp_losses.append(mtp_loss.item())
        if (step + 1) % 10 == 0:
            print(
                f"step={step + 1}",
                f"task={task_loss.item():.6f}",
                f"mtp={mtp_loss.item():.6f}",
                f"aux={aux_loss.item():.6f}",
                f"total={total_loss.item():.6f}",
            )

    assert torch.isfinite(torch.tensor(mtp_losses)).all()
    assert mtp_losses[-1] < mtp_losses[0]

def test_mtp_checkpoint_roundtrip_preserves_mtp_outputs(tmp_path):
    torch.manual_seed(123)
    cfg = make_cfg(mtp_enabled=True)
    model = GPTModelV5(cfg).eval()
    ids = torch.tensor([[10, 11, 12, 13, 14]])

    with torch.no_grad():
        _, before, _ = model.forward_train(ids)

    path = tmp_path / "mtp_ckpt.pt"
    save_checkpoint(path, model, cfg)

    checkpoint = load_checkpoint(path)
    # 契约一：config 必须带回 mtp_enabled，否则光有权重无法重建结构
    assert checkpoint["config"]["mtp_enabled"] is True

    restored = GPTModelV5(checkpoint["config"]).eval()
    restored.load_state_dict(checkpoint["model_state_dict"])

    with torch.no_grad():
        _, after, _ = restored.forward_train(ids)

    torch.testing.assert_close(after, before)


def test_mtp_checkpoint_config_mismatch_is_rejected():
    torch.manual_seed(123)
    enabled = GPTModelV5(make_cfg(mtp_enabled=True))
    disabled = GPTModelV5(make_cfg())

    # 契约二：关闭 MTP 的权重载入启用模型 → 缺 mtp.* 键，strict 必须报错
    with pytest.raises(RuntimeError):
        enabled.load_state_dict(disabled.state_dict(), strict=True)

    # 反向：启用 MTP 的权重载入关闭模型 → 多出 mtp.* 键，同样必须报错
    with pytest.raises(RuntimeError):
        disabled.load_state_dict(enabled.state_dict(), strict=True)


def test_mtp_incremental_matches_full_sequence():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).eval()
    ids = torch.tensor([[10, 11, 12, 13, 14]])  # T=5 → MTP 3 行

    with torch.no_grad():
        hidden, _, _ = model.forward_features(ids)

        full_logits, _ = model.mtp(
            hidden[:, :-2],
            ids[:, 1:-1],
            model.tok_emb,
            model.final_norm,
            model.out_head,
        )

        step_logits = []
        past_kv = None
        for t in range(ids.shape[1] - 2):
            out, past_kv = model.mtp(
                hidden[:, t:t + 1],
                ids[:, t + 1:t + 2],
                model.tok_emb,
                model.final_norm,
                model.out_head,
                past_kv=past_kv,
                position_offset=t,
            )
            step_logits.append(out)

        incremental_logits = torch.cat(step_logits, dim=1)

    assert full_logits.shape == (1, 3, 64)
    torch.testing.assert_close(incremental_logits, full_logits)
    # MTP 自己的 cache 长度必须等于走过的步数
    assert past_kv[0].shape[2] == ids.shape[1] - 2


def test_mtp_rope_positions_are_shift_invariant():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).eval()
    ids = torch.tensor([[10, 11, 12, 13, 14]])

    with torch.no_grad():
        hidden, _, _ = model.forward_features(ids)

        base, _ = model.mtp(
            hidden[:, :-2], ids[:, 1:-1],
            model.tok_emb, model.final_norm, model.out_head,
        )
        shifted, _ = model.mtp(
            hidden[:, :-2], ids[:, 1:-1],
            model.tok_emb, model.final_norm, model.out_head,
            position_offset=5,
        )

    # RoPE 只通过相对距离起作用：整体平移不改变结果
    torch.testing.assert_close(shifted, base)


def test_mtp_position_gap_changes_output():
    torch.manual_seed(123)
    model = GPTModelV5(make_cfg(mtp_enabled=True)).eval()
    ids = torch.tensor([[10, 11, 12, 13, 14]])

    with torch.no_grad():
        hidden, _, _ = model.forward_features(ids)

        # 第一步：h_0 + ids[1]，RoPE 位置 0
        _, past_kv = model.mtp(
            hidden[:, 0:1], ids[:, 1:2],
            model.tok_emb, model.final_norm, model.out_head,
            position_offset=0,
        )

        # 第二步：h_2 + ids[3]，真实主位置是 2
        contiguous, _ = model.mtp(
            hidden[:, 2:3], ids[:, 3:4],
            model.tok_emb, model.final_norm, model.out_head,
            past_kv=past_kv,
            position_offset=1,   # 错误：独立连续计数
        )
        gapped, _ = model.mtp(
            hidden[:, 2:3], ids[:, 3:4],
            model.tok_emb, model.final_norm, model.out_head,
            past_kv=past_kv,
            position_offset=2,   # 正确：主序列位置
        )

    # 跳位必须体现在 position_offset 上，否则 MTP 看到错误的相对距离
    assert not torch.allclose(contiguous, gapped, atol=1e-6)


def test_mtp_speculative_matches_greedy_baseline():
    torch.manual_seed(123)
    cfg = make_cfg(mtp_enabled=True, context_length=16, n_layers=2)
    model = GPTModelV5(cfg).eval()

    prompt = torch.tensor([[1, 2, 3]])

    expected = generate(
        model,
        prompt.clone(),
        max_new_tokens=8,
        context_size=cfg["context_length"],
        temperature=0.0,
    )
    actual, stats = generate_with_mtp(
        model,
        prompt.clone(),
        max_new_tokens=8,
        return_stats=True,
    )

    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)
    assert stats["rounds"] > 0
    print("stats:", stats)


class OracleDraft(torch.nn.Module):
    """草稿永远等于主模型在 a 位置的权威预测，用来强制走接受分支。"""

    def __init__(self, model, state):
        super().__init__()
        # 用 dict 存引用：直接 self.model = model 会把 model 注册成子模块，成环
        self.ref = {"model": model, "state": state}

    def forward(self, h_last, a, tok_emb, final_norm, out_head,
                past_kv=None, position_offset=None):
        model = self.ref["model"]
        state = self.ref["state"]
        # mtp_decode 传进来的是 h_last 的主序列位置 = 已提交长度 - 1
        committed_len = position_offset + 1
        state["recording"] = False      # 自己这次前向不能覆盖记录
        hidden, _, _ = model.forward_features(
            a,
            past_kv=state["past_kv"],
            position_offset=committed_len,
        )
        state["recording"] = True
        logits = out_head(final_norm(hidden))
        return logits, past_kv          # MTP 自身 cache 原样传回


def test_mtp_speculative_accepts_every_draft():
    torch.manual_seed(123)
    cfg = make_cfg(mtp_enabled=True, context_length=16, n_layers=2)
    model = GPTModelV5(cfg).eval()

    state = {"past_kv": None, "recording": True}
    real_forward_features = model.forward_features

    def recording(x, past_kv=None, position_offset=None, return_router_info=False):
        hidden, present, router_infos = real_forward_features(
            x,
            past_kv=past_kv,
            position_offset=position_offset,
            return_router_info=return_router_info,
        )
        if state["recording"]:
            state["past_kv"] = present
        return hidden, present, router_infos

    model.forward_features = recording
    model.mtp = OracleDraft(model, state)

    prompt = torch.tensor([[1, 2, 3]])
    expected = generate(
        model,
        prompt.clone(),
        max_new_tokens=7,
        context_size=cfg["context_length"],
        temperature=0.0,
    )
    actual, stats = generate_with_mtp(
        model,
        prompt.clone(),
        max_new_tokens=7,
        return_stats=True,
    )

    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)
    assert stats == {"rounds": 4, "accepted": 4, "rejected": 0}


def test_mtp_trace_matches_round_outcomes():
    torch.manual_seed(123)
    cfg = make_cfg(
        mtp_enabled=True,
        context_length=16,
        n_layers=2,
    )
    model = GPTModelV5(cfg).eval()

    _, stats, trace = generate_with_mtp(
        model,
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=4,
        return_trace=True,
    )

    assert len(trace) == stats["rounds"]
    assert stats["accepted"] == sum(
        row["accepted"] for row in trace
    )
    assert stats["rejected"] == (
        len(trace) - stats["accepted"]
    )

    for row in trace:
        assert row["accepted"] == (row["b"] == row["c"])


def test_mtp_on_token_returns_committed_tokens_in_order():
    torch.manual_seed(123)
    cfg = make_cfg(
        mtp_enabled=True,
        context_length=16,
        n_layers=2,
    )
    model = GPTModelV5(cfg).eval()

    prompt = torch.tensor([[1, 2, 3]])
    expected = generate(
        model,
        prompt.clone(),
        max_new_tokens=4,
        context_size=cfg["context_length"],
        temperature=0.0,
    )

    emitted = []
    actual, stats, trace = generate_with_mtp(
        model,
        prompt.clone(),
        max_new_tokens=4,
        return_trace=True,
        on_token=emitted.append,
    )

    assert torch.equal(actual, expected)
    assert emitted == actual[0, prompt.shape[1]:].tolist()
