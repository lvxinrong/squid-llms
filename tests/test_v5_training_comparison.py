import torch
import torch.nn.functional as F

from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe.moe_metrics import moe_load_balancing_loss


def make_model(ffn_type):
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
        "ffn_type": ffn_type,
    }
    return GPTModelV5(cfg)


def train_model(model, input_ids, steps=5):
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    initial_loss = None
    final_loss = None

    for _ in range(steps):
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

        if router_infos:
            aux_loss = torch.stack([
                moe_load_balancing_loss(
                    info["router_logits"],
                    info["top_k_indices"],
                )
                for info in router_infos
            ]).mean()
        else:
            aux_loss = torch.tensor(0.0)

        total_loss = task_loss + 0.01 * aux_loss
        total_loss.backward()
        optimizer.step()

        if initial_loss is None:
            initial_loss = task_loss.item()
        final_loss = task_loss.item()

    return initial_loss, final_loss


def test_dense_and_moe_training_both_reduce_loss():
    torch.manual_seed(123)
    dense = make_model("dense")
    moe = make_model("moe")

    with torch.no_grad():
        for name, parameter in dense.named_parameters():
            if ".ffn." not in name:
                moe.get_parameter(name).copy_(parameter)

        for dense_block, moe_block in zip(
            dense.trf_block,
            moe.trf_block,
        ):
            moe_block.ffn.shared_expert.load_state_dict(
                dense_block.ffn.state_dict()
            )

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    dense_initial, dense_final = train_model(
        dense,
        input_ids,
    )
    moe_initial, moe_final = train_model(
        moe,
        input_ids,
    )

    print(
        "dense:",
        dense_initial,
        "->",
        dense_final,
    )
    print(
        "moe:",
        moe_initial,
        "->",
        moe_final,
    )

    assert dense_final < dense_initial
    assert moe_final < moe_initial
