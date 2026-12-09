import runpy
from pathlib import Path

import torch


namespace = runpy.run_path(str(
    Path(__file__).resolve().parents[2]
    / "scripts/v5_generation_benchmark.py"
))


def make_models():
    cfg = {
        **namespace["DEFAULT_CONFIG"],
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 16,
    }
    return namespace["build_models"](cfg)


def test_benchmark_models_share_non_ffn_weights():
    dense, moe = make_models()

    for name, parameter in dense.named_parameters():
        if ".ffn." not in name:
            assert torch.equal(
                parameter,
                moe.get_parameter(name),
            )


def test_benchmark_models_share_shared_expert_weights():
    dense, moe = make_models()

    for dense_block, moe_block in zip(
        dense.trf_block,
        moe.trf_block,
    ):
        dense_state = dense_block.ffn.state_dict()
        moe_state = moe_block.ffn.shared_expert.state_dict()

        for key, value in dense_state.items():
            assert torch.equal(value, moe_state[key])


def test_benchmark_models_forward():
    dense, moe = make_models()
    input_ids = torch.randint(0, 64, (1, 4))

    dense_logits, _ = dense(input_ids, use_cache=True)
    moe_logits, _ = moe(input_ids, use_cache=True)

    assert dense_logits.shape == (1, 4, 64)
    assert moe_logits.shape == (1, 4, 64)

def test_benchmark_supports_mla_attention_type():
    cfg = {
        **namespace["DEFAULT_CONFIG"],
        "vocab_size": 64,
        "emb_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 16,
        "attention_type": "mla",
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
    }

    dense, moe = namespace["build_models"](cfg)

    for model in (dense, moe):
        input_ids = torch.randint(0, 64, (1, 4))
        logits, past_kv = model.eval()(
            input_ids,
            use_cache=True,
        )

        assert logits.shape == (1, 4, 64)
        latent_kv, k_rope = past_kv[0]
        assert latent_kv.shape == (1, 1, 4, 4)
        assert k_rope.shape == (1, 1, 4, 2)

