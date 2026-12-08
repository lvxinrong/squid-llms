from squid.model.v5_forge.gpt import GPTModelV5
from squid.model.v5_forge.moe_params import (
    count_parameters,
    model_parameter_report,
    moe_ffn_parameter_report,
)
from squid.model.v5_forge.moe.moe_sparse import SparseMiniMoEFFN


def make_model(ffn_type):
    return GPTModelV5({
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
    })


def test_moe_ffn_parameter_report_uses_topk_and_shared_expert():
    ffn = SparseMiniMoEFFN({
        "emb_dim": 8,
        "ffn_dim": 16,
        "num_experts": 4,
        "top_k": 2,
        "ffn_bias": False,
    })

    report = moe_ffn_parameter_report(ffn)

    # 每个 SwiGLUFFN：8×16 + 8×16 + 16×8 = 384
    assert report["single_routed_expert"] == 384
    assert report["shared_expert"] == 384
    assert report["router"] == 32

    # Router + 全部 4 个 Routed Experts + Shared Expert
    assert report["total"] == 32 + 4 * 384 + 384

    # Router + Top-2 Routed Experts + Shared Expert
    assert report["active_per_token"] == 32 + 2 * 384 + 384


def test_model_parameter_report_distinguishes_total_and_active():
    model = make_model("moe")
    report = model_parameter_report(model)

    assert report["total_parameters"] == count_parameters(model)
    assert report["num_moe_layers"] == 2
    assert report["ffn_type"] == "moe"

    assert (
        report["activated_parameters_per_token"]
        < report["total_parameters"]
    )
    assert (
        report["non_moe_parameters"]
        + report["moe_active_parameters_per_token"]
        == report["activated_parameters_per_token"]
    )


def test_dense_model_active_parameters_equal_total():
    model = make_model("dense")
    report = model_parameter_report(model)

    assert report["num_moe_layers"] == 0
    assert report["ffn_type"] == "dense"
    assert (
        report["activated_parameters_per_token"]
        == report["total_parameters"]
    )
