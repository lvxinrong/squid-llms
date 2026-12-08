import torch

from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe.moe_metrics import moe_load_balancing_loss



def make_model(attention_type="gqa"):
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
        "attention_type": attention_type,
    }

    if attention_type == "mla":
        cfg.update({
            "kv_lora_rank": 4,
            "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 2,
            "v_head_dim": 4,
        })

    return GPTModelV5(cfg).eval()



def test_v5_gpt_output_cache_and_tied_embedding_shapes():
    model = make_model()
    input_ids = torch.randint(0, 64, (2, 3))

    logits, past_kv = model(
        input_ids,
        use_cache=True,
    )

    assert logits.shape == (2, 3, 64)
    assert len(past_kv) == 2

    for keys, values in past_kv:
        assert keys.shape == (2, 2, 3, 4)
        assert values.shape == (2, 2, 3, 4)

    assert model.out_head.weight is model.tok_emb.weight


def test_v5_gpt_incremental_decode_matches_full_forward():
    torch.manual_seed(123)
    model = make_model()
    input_ids = torch.randint(0, 64, (1, 4))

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
            position_offset=index,
        )
        incremental_logits.append(logits)

    incremental_logits = torch.cat(
        incremental_logits,
        dim=1,
    )

    torch.testing.assert_close(
        incremental_logits,
        full_logits,
        rtol=1e-5,
        atol=1e-6,
    )
    assert len(full_cache) == 2
    assert past_kv[0][0].shape[2] == input_ids.shape[1]


def test_v5_gpt_router_info_reaches_aux_loss_and_router_grad():
    torch.manual_seed(123)
    model = make_model()
    input_ids = torch.randint(0, 64, (1, 4))

    logits, past_kv, router_infos = model(
        input_ids,
        use_cache=True,
        return_router_info=True,
    )

    assert past_kv is not None
    assert len(router_infos) == 2

    with torch.no_grad():
        baseline_logits, _ = model(
            input_ids,
            use_cache=True,
        )
    torch.testing.assert_close(logits, baseline_logits)

    aux_loss = torch.stack([
        moe_load_balancing_loss(
            info["router_logits"],
            info["top_k_indices"],
        )
        for info in router_infos
    ]).mean()

    total_loss = logits.square().mean() + 0.01 * aux_loss
    total_loss.backward()

    for block in model.trf_block:
        grad = block.ffn.router.weight.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0


def test_v5_gpt_layers_have_independent_modules():
    model = make_model()
    first = model.trf_block[0]
    second = model.trf_block[1]

    assert first.att is not second.att
    assert first.ffn is not second.ffn

    assert first.ffn.router.weight is not second.ffn.router.weight
    assert (
        first.ffn.router.weight.data_ptr()
        != second.ffn.router.weight.data_ptr()
    )


def test_v5_gpt_mla_cache_uses_latent_representation():
    model = make_model("mla")
    input_ids = torch.randint(0, 64, (1, 3))

    logits, past_kv = model(
        input_ids,
        use_cache=True,
    )

    assert logits.shape == (1, 3, 64)
    assert len(past_kv) == 2

    for latent_kv, k_rope in past_kv:
        assert latent_kv.shape == (1, 1, 3, 4)
        assert k_rope.shape == (1, 1, 3, 2)


def test_v5_gpt_mla_incremental_decode_matches_full_forward():
    torch.manual_seed(123)
    model = make_model("mla")
    input_ids = torch.randint(0, 64, (1, 4))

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
            position_offset=index,
        )
        incremental_logits.append(logits)

    incremental_logits = torch.cat(
        incremental_logits,
        dim=1,
    )

    torch.testing.assert_close(
        incremental_logits,
        full_logits,
        rtol=1e-5,
        atol=1e-6,
    )
    assert len(full_cache) == 2
    assert past_kv[0][0].shape[2] == input_ids.shape[1]

