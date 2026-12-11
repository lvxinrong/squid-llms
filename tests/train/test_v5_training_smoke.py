import torch
import torch.nn.functional as F

from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe.moe_metrics import (
    moe_load_balancing_loss,
    moe_router_stats,
)


def test_v5_moe_training_smoke_reduces_task_loss():
    torch.manual_seed(123)

    cfg = {
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "num_experts": 4,
        "top_k": 2,
        "context_length": 8,
        "drop_rate": 0.0,
        "tie_word_embeddings": True,
    }
    model = GPTModelV5(cfg)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    initial_task_loss = None
    final_task_loss = None
    aux_coef = 0.01

    for step in range(5):
        optimizer.zero_grad(set_to_none=True)

        logits, _, router_infos = model(
            input_ids,
            use_cache=False,
            return_router_info=True,
        )

        task_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            input_ids[:, 1:].reshape(-1),
        )
        aux_loss = torch.stack([
            moe_load_balancing_loss(
                info["router_logits"],
                info["top_k_indices"],
            )
            for info in router_infos
        ]).mean()

        total_loss = task_loss + aux_coef * aux_loss
        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
        optimizer.step()

        if initial_task_loss is None:
            initial_task_loss = task_loss.item()
        final_task_loss = task_loss.item()

        print(
            f"step={step + 1}",
            f"task_loss={task_loss.item():.6f}",
            f"aux_loss={aux_loss.item():.6f}",
            f"total_loss={total_loss.item():.6f}",
        )

    assert initial_task_loss is not None
    assert final_task_loss < initial_task_loss

    with torch.no_grad():
        _, _, router_infos = model(
            input_ids,
            use_cache=False,
            return_router_info=True,
        )

    for info in router_infos:
        stats = moe_router_stats(
            info["router_logits"],
            info["top_k_indices"],
        )
        torch.testing.assert_close(
            stats["assignment_fractions"].sum(),
            torch.tensor(1.0),
        )
        torch.testing.assert_close(
            stats["mean_router_probs"].sum(),
            torch.tensor(1.0),
        )


def test_v5_mla_training_smoke_reduces_task_loss():
    torch.manual_seed(123)

    cfg = {
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "num_experts": 4,
        "top_k": 2,
        "context_length": 8,
        "drop_rate": 0.0,
        "tie_word_embeddings": True,
        "attention_type": "mla",
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
    }
    model = GPTModelV5(cfg)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    losses = []

    for step in range(5):
        optimizer.zero_grad(set_to_none=True)

        logits, _, router_infos = model(
            input_ids,
            use_cache=False,
            return_router_info=True,
        )
        task_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            input_ids[:, 1:].reshape(-1),
        )
        aux_loss = torch.stack([
            moe_load_balancing_loss(
                info["router_logits"],
                info["top_k_indices"],
            )
            for info in router_infos
        ]).mean()

        total_loss = task_loss + 0.01 * aux_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
        optimizer.step()

        losses.append(task_loss.item())
        print(
            f"step={step + 1}",
            f"task_loss={task_loss.item():.6f}",
            f"aux_loss={aux_loss.item():.6f}",
        )

    assert torch.isfinite(torch.tensor(losses)).all().item()
    assert losses[-1] < losses[0]

    for block in model.trf_block:
        attention = block.att
        modules = (
            attention.q_proj,
            attention.out_proj,
            attention.projector.kv_down,
            attention.projector.k_up,
            attention.projector.v_up,
            attention.projector.k_rope_proj,
        )

        for module in modules:
            grad = module.weight.grad
            assert grad is not None
            assert torch.isfinite(grad).all()


def test_v5_linear_training_smoke_reduces_task_loss():
    torch.manual_seed(123)

    cfg = {
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "drop_rate": 0.0,
        "tie_word_embeddings": True,
        "ffn_type": "dense",
        "attention_type": "linear",
    }
    model = GPTModelV5(cfg).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )
    input_ids = torch.tensor([
        [1, 2, 3, 4, 5, 6, 7, 8],
    ])
    losses = []

    for step in range(5):
        optimizer.zero_grad(set_to_none=True)

        logits = model(input_ids)
        task_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            input_ids[:, 1:].reshape(-1),
        )

        task_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
        optimizer.step()

        losses.append(task_loss.item())
        print(
            f"step={step + 1}",
            f"task_loss={task_loss.item():.6f}",
        )

    assert torch.isfinite(torch.tensor(losses)).all().item()
    assert losses[-1] < losses[0]

    for block in model.trf_block:
        attention = block.att
        modules = (
            attention.W_query,
            attention.W_key,
            attention.W_value,
            attention.out_proj,
        )

        for module in modules:
            grad = module.weight.grad
            assert grad is not None
            assert torch.isfinite(grad).all()
            assert grad.abs().sum() > 0


def test_v5_gated_delta_training_smoke_reduces_task_loss():
    torch.manual_seed(123)

    cfg = {
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "drop_rate": 0.0,
        "tie_word_embeddings": True,
        "ffn_type": "dense",
        "attention_type": "gated_delta",
    }
    model = GPTModelV5(cfg).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )
    input_ids = torch.tensor([
        [1, 2, 3, 4, 5, 6, 7, 8],
    ])
    losses = []

    for step in range(5):
        optimizer.zero_grad(set_to_none=True)

        logits = model(input_ids)
        task_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            input_ids[:, 1:].reshape(-1),
        )

        task_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
        optimizer.step()

        losses.append(task_loss.item())
        print(
            f"step={step + 1}",
            f"task_loss={task_loss.item():.6f}",
        )

    assert torch.isfinite(torch.tensor(losses)).all().item()
    assert losses[-1] < losses[0]

    for block in model.trf_block:
        attention = block.att
        modules = (
            attention.W_query,
            attention.W_key,
            attention.W_value,
            attention.alpha_proj,
            attention.beta_proj,
            attention.out_proj,
        )

        for module in modules:
            grad = module.weight.grad
            assert grad is not None
            assert torch.isfinite(grad).all()
            assert grad.abs().sum() > 0


def test_v5_selective_ssm_training_smoke_reduces_task_loss():
    torch.manual_seed(123)

    cfg = {
        "vocab_size": 64,
        "emb_dim": 16,
        "state_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "drop_rate": 0.0,
        "tie_word_embeddings": True,
        "ffn_type": "dense",
        "attention_type": "selective_ssm",
    }
    model = GPTModelV5(cfg).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )
    input_ids = torch.tensor([
        [1, 2, 3, 4, 5, 6, 7, 8],
    ])
    losses = []

    for step in range(5):
        optimizer.zero_grad(set_to_none=True)

        logits = model(input_ids)
        task_loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, 64),
            input_ids[:, 1:].reshape(-1),
        )

        task_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
        optimizer.step()

        losses.append(task_loss.item())
        print(
            f"step={step + 1}",
            f"task_loss={task_loss.item():.6f}",
        )

    assert torch.isfinite(torch.tensor(losses)).all().item()
    assert losses[-1] < losses[0]

    for block in model.trf_block:
        attention = block.att

        for name in (
            "delta_proj",
            "B_proj",
            "C_proj",
            "out_proj",
        ):
            grad = getattr(attention, name).weight.grad
            assert grad is not None
            assert torch.isfinite(grad).all()
            assert grad.abs().sum() > 0

        assert attention.A_log.grad is not None
        assert torch.isfinite(attention.A_log.grad).all()
        assert attention.A_log.grad.abs().sum() > 0
