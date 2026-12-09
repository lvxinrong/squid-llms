import torch

from squid.model.v5_forge.attention.attention import V5Attention


def make_attention():
    cfg = {
        "emb_dim": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "context_length": 8,
        "attention_bias": False,
        "eps": 1e-6,
        "rope_theta": 10000.0,
    }
    return V5Attention(cfg).eval()


def test_v5_attention_output_and_gqa_shapes():
    model = make_attention()
    x = torch.randn(2, 3, 16)

    output, (keys, values) = model(x)

    assert output.shape == (2, 3, 16)
    assert keys.shape == (2, 2, 3, 4)
    assert values.shape == (2, 2, 3, 4)


def test_v5_attention_future_tokens_do_not_change_past():
    model = make_attention()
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


def test_v5_attention_incremental_decode_matches_full_forward():
    torch.manual_seed(123)
    model = make_attention()
    x = torch.randn(1, 4, 16)

    full_output, full_cache = model(x)

    incremental_outputs = []
    past_kv = None

    for index in range(x.shape[1]):
        output, past_kv = model(
            x[:, index:index + 1],
            past_kv=past_kv,
            position_offset=index,
        )
        incremental_outputs.append(output)

    incremental_output = torch.cat(
        incremental_outputs,
        dim=1,
    )

    torch.testing.assert_close(
        incremental_output,
        full_output,
        rtol=1e-5,
        atol=1e-6,
    )
    assert past_kv[0].shape[2] == x.shape[1]
    assert full_cache[0].shape[2] == x.shape[1]
