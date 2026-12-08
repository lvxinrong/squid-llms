from squid.model.v5_forge.moe.moe_sparse import SparseMiniMoEFFN


def count_parameters(module):
    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


def moe_ffn_parameter_report(ffn):
    if not isinstance(ffn, SparseMiniMoEFFN):
        raise TypeError("ffn 必须是 SparseMiniMoEFFN")

    router = count_parameters(ffn.router)
    shared = count_parameters(ffn.shared_expert)
    routed_expert = count_parameters(ffn.experts[0])

    total = count_parameters(ffn)
    active = (
        router
        + shared
        + ffn.top_k * routed_expert
    )

    return {
        "total": total,
        "active_per_token": active,
        "router": router,
        "shared_expert": shared,
        "single_routed_expert": routed_expert,
        "num_experts": ffn.num_experts,
        "top_k": ffn.top_k,
    }


def model_parameter_report(model):
    total_parameters = count_parameters(model)

    moe_ffns = [
        block.ffn
        for block in model.trf_block
        if isinstance(block.ffn, SparseMiniMoEFFN)
    ]

    moe_total = sum(
        count_parameters(ffn)
        for ffn in moe_ffns
    )
    moe_active = sum(
        moe_ffn_parameter_report(ffn)["active_per_token"]
        for ffn in moe_ffns
    )

    non_moe = total_parameters - moe_total

    return {
        "total_parameters": total_parameters,
        "activated_parameters_per_token": (
            non_moe + moe_active
        ),
        "non_moe_parameters": non_moe,
        "moe_total_parameters": moe_total,
        "moe_active_parameters_per_token": moe_active,
        "num_moe_layers": len(moe_ffns),
        "ffn_type": "moe" if moe_ffns else "dense",
    }
