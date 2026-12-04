import torch

from squid.model.v5_forge.mla import MLAKVProjector


def make_projector():
    cfg = {
        "emb_dim": 16,
        "n_heads": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
        "rope_theta": 10000.0,
    }
    return MLAKVProjector(cfg).eval()


def test_mla_projector_shapes():
    model = make_projector()
    x = torch.randn(2, 3, 16)

    output = model(x)

    assert output["latent_kv"].shape == (2, 1, 3, 4)
    assert output["k_nope"].shape == (2, 4, 3, 2)
    assert output["values"].shape == (2, 4, 3, 4)
    assert output["k_rope"].shape == (2, 1, 3, 2)


def test_mla_position_offset_only_changes_rope_branch():
    model = make_projector()
    x = torch.randn(1, 3, 16)

    first = model(x, position_offset=0)
    shifted = model(x, position_offset=5)

    torch.testing.assert_close(
        first["latent_kv"],
        shifted["latent_kv"],
    )
    torch.testing.assert_close(
        first["k_nope"],
        shifted["k_nope"],
    )
    torch.testing.assert_close(
        first["values"],
        shifted["values"],
    )

    assert not torch.allclose(
        first["k_rope"],
        shifted["k_rope"],
    )


def test_mla_incremental_cache_matches_full_projection():
    torch.manual_seed(123)
    model = make_projector()
    x = torch.randn(1, 4, 16)

    full = model(x)
    prefix = model(x[:, :2])
    suffix = model(
        x[:, 2:],
        position_offset=2,
    )

    for key in (
        "latent_kv",
        "k_nope",
        "values",
        "k_rope",
    ):
        incremental = torch.cat(
            [prefix[key], suffix[key]],
            dim=2,
        )
        torch.testing.assert_close(
            incremental,
            full[key],
        )
