import torch
import torch.nn.functional as F


def causal_loop(q, k, v, feature_map=None):
    if feature_map is not None:
        q = feature_map(q)
        k = feature_map(k)

    S = torch.zeros(2, 1)
    z = torch.zeros(2)
    ys = []

    for qt, kt, vt in zip(q, k, v):
        S = S + kt[:, None] * vt[None, :]
        z = z + kt
        yt = (qt @ S) / (qt @ z)
        ys.append(yt.item())

    return ys

def direct_causal(q, k, v, feature_map=None):
    if feature_map is not None:
        q = feature_map(q)
        k = feature_map(k)

    ys = []

    for t, qt in enumerate(q):
        k_history = k[:t + 1]
        v_history = v[:t + 1]

        scores = (k_history * qt).sum(dim=1)
        numerator = (scores[:, None] * v_history).sum(dim=0)
        denominator = scores.sum()

        yt = numerator / denominator
        ys.append(yt.item())

    return ys

k = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
])

v = torch.tensor([
    [10.0],
    [20.0],
    [30.0],
])

q = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
])

def test_causal():

    baseline = causal_loop(q, k, v)

    v_changed = v.clone()
    v_changed[2, 0] = 100.0  # 只改未来 Token 3

    changed = causal_loop(q, k, v_changed)

    print("baseline =", baseline)
    print("changed  =", changed)

    assert baseline[:2] == changed[:2]
    assert baseline[2] != changed[2]

def test_direct_matches_recurrent():
    direct = direct_causal(q, k, v)
    recurrent = causal_loop(q, k, v)

    print("direct    =", direct)
    print("recurrent =", recurrent)

    torch.testing.assert_close(
        torch.tensor(direct),
        torch.tensor(recurrent),
    )

def test_elu_feature_map_matches():
    feature_map = lambda x: F.elu(x) + 1

    direct = direct_causal(q, k, v, feature_map)
    recurrent = causal_loop(q, k, v, feature_map)

    print("direct    =", direct)
    print("recurrent =", recurrent)

    torch.testing.assert_close(
        torch.tensor(direct),
        torch.tensor(recurrent),
    )