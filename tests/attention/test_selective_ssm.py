import torch

from squid.model.v5_forge.attention.selective_ssm import (
    selective_ssm_recurrent,
)
from squid.model.v5_forge.attention.selective_ssm import (
    V5SelectiveSSM,
)
from squid.model.v5_forge.gpt import GPTModelV5
from squid.checkpoints.store import (
    load_checkpoint,
    save_checkpoint,
)



def test_selective_ssm_known_two_steps():
    # B=1、T=2、D=1
    x = torch.tensor(
        [[1.0], [0.0]],
        dtype=torch.float64,
    ).unsqueeze(0)
    A = torch.tensor([-1.0], dtype=torch.float64)
    delta = torch.full(
        (1, 2, 1),
        0.1,
        dtype=torch.float64,
    )
    B = torch.ones(1, 2, 1, dtype=torch.float64)
    C = torch.ones(1, 2, 1, dtype=torch.float64)

    output, h = selective_ssm_recurrent(
        x,
        A,
        delta,
        B,
        C,
    )

    # h1 = 0.1
    # h2 = exp(-0.1) * 0.1
    expected_output = torch.tensor(
        [[0.1], [0.0904837418]],
        dtype=torch.float64,
    ).unsqueeze(0)

    torch.testing.assert_close(
        output,
        expected_output,
        rtol=1e-8,
        atol=1e-8,
    )
    torch.testing.assert_close(
        h,
        expected_output[:, -1],
        rtol=1e-8,
        atol=1e-8,
    )


def test_selective_ssm_incremental_matches_full():
    torch.manual_seed(0)

    x = torch.randn(2, 4, 3, dtype=torch.float64)
    A = -torch.rand(3, dtype=torch.float64) - 0.1
    delta = torch.rand(2, 4, 3, dtype=torch.float64) + 0.01
    B = torch.randn(2, 4, 3, dtype=torch.float64)
    C = torch.randn(2, 4, 3, dtype=torch.float64)

    full_output, full_state = selective_ssm_recurrent(
        x,
        A,
        delta,
        B,
        C,
    )

    incremental_outputs = []
    past_state = None

    for index in range(x.shape[1]):
        output, past_state = selective_ssm_recurrent(
            x[:, index:index + 1],
            A,
            delta[:, index:index + 1],
            B[:, index:index + 1],
            C[:, index:index + 1],
            past_state=past_state,
        )
        incremental_outputs.append(output)

    incremental_output = torch.cat(
        incremental_outputs,
        dim=1,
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


def make_selective_ssm():
    return V5SelectiveSSM({
        "emb_dim": 8,
        "state_dim": 8,
        "attention_bias": False,
    }).eval()


def test_v5_selective_ssm_output_and_state_shapes():
    model = make_selective_ssm()
    x = torch.randn(2, 3, 8)

    output, h = model(x)

    assert output.shape == (2, 3, 8)
    assert h.shape == (2, 8)


def test_v5_selective_ssm_future_does_not_change_past():
    model = make_selective_ssm()

    first = torch.randn(1, 3, 8)
    second = first.clone()
    second[:, 2] = torch.randn(8)

    first_output, _ = model(first)
    second_output, _ = model(second)

    torch.testing.assert_close(
        first_output[:, :2],
        second_output[:, :2],
        rtol=1e-5,
        atol=1e-6,
    )


def test_v5_selective_ssm_incremental_matches_full():
    torch.manual_seed(123)
    model = make_selective_ssm()
    x = torch.randn(1, 4, 8)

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

def test_v5_gpt_selective_ssm_incremental_matches_full():
    torch.manual_seed(123)

    model = GPTModelV5({
        "vocab_size": 32,
        "emb_dim": 16,
        "state_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "ffn_type": "dense",
        "attention_type": "selective_ssm",
        "drop_rate": 0.0,
    }).eval()

    input_ids = torch.randint(0, 32, (1, 5))

    full_logits, full_cache = model(
        input_ids,
        use_cache=True,
    )

    incremental_logits = []
    past_state = None

    for index in range(input_ids.shape[1]):
        logits, past_state = model(
            input_ids[:, index:index + 1],
            past_kv=past_state,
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

    for h_full, h_inc in zip(full_cache, past_state):
        assert h_full.shape == (1, 16)
        torch.testing.assert_close(
            h_full,
            h_inc,
            rtol=1e-5,
            atol=1e-6,
        )

def test_v5_selective_ssm_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(321)

    cfg = {
        "vocab_size": 32,
        "emb_dim": 16,
        "state_dim": 16,
        "ffn_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "head_dim": 4,
        "context_length": 8,
        "ffn_type": "dense",
        "attention_type": "selective_ssm",
        "drop_rate": 0.0,
    }

    model = GPTModelV5(cfg).eval()
    input_ids = torch.randint(0, 32, (1, 5))

    with torch.no_grad():
        before, before_cache = model(
            input_ids,
            use_cache=True,
        )

    path = tmp_path / "selective_ssm.pt"
    save_checkpoint(
        path,
        model,
        cfg,
        purpose="Selective SSM checkpoint roundtrip",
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

    assert checkpoint["config"]["attention_type"] == "selective_ssm"
    torch.testing.assert_close(before, after)

    for h_before, h_after in zip(before_cache, after_cache):
        torch.testing.assert_close(h_before, h_after)

