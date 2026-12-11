import torch


def test_detach_preserves_forward_but_truncates_earlier_gradient():
    # 完整计算图：s1 = 2，s2 = 1，L = 1
    u1_full = torch.tensor(
        [2.0],
        requires_grad=True,
    )
    u2_full = torch.tensor(
        [0.0],
        requires_grad=True,
    )

    s0 = torch.tensor(0.0)
    s1_full = 0.5 * s0 + u1_full
    s2_full = 0.5 * s1_full + u2_full
    loss_full = s2_full.square()

    loss_full.backward()

    assert s2_full.item() == 1.0
    assert loss_full.item() == 1.0

    # dL/du1 = 2*s2 * 0.5 = 1
    assert u1_full.grad.item() == 1.0

    # dL/du2 = 2*s2 = 2
    assert u2_full.grad.item() == 2.0

    # 使用另一组输入，避免两次 backward 的梯度累加
    u1_detached = torch.tensor(
        [2.0],
        requires_grad=True,
    )
    u2_detached = torch.tensor(
        [0.0],
        requires_grad=True,
    )

    s1 = 0.5 * s0 + u1_detached

    # 前向值不变，但第一步与后续计算图被切断
    s1_detached = s1.detach()
    s2_detached = 0.5 * s1_detached + u2_detached
    loss_detached = s2_detached.square()

    loss_detached.backward()

    # 前向结果完全相同
    assert s2_detached.item() == 1.0
    assert loss_detached.item() == 1.0

    # 早期写入 u1 没有任何梯度路径
    assert u1_detached.grad is None

    # 当前步 u2 的梯度仍然正常
    assert u2_detached.grad.item() == 2.0
