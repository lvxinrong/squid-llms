import torch

def compute_inv_freq(head_dim, base=10000.0):
    if head_dim % 2 != 0:
        raise ValueError("head_dim 必须是偶数")

    channel_range = torch.arange(
        0,
        head_dim,
        2,
        dtype=torch.float32,
    )
    return 1.0 / (base ** (channel_range / head_dim))


def compute_cos_sin(position_ids, inv_freq):
    freqs = torch.outer(
        position_ids.float(),
        inv_freq,
    )
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    if x.shape[-1] % 2 != 0:
        raise ValueError("RoPE 输入的最后一维必须是偶数")

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]

    # [T, D/2] → [1, 1, T, D/2]
    # 广播到所有 Batch 和 Head
    cos = cos[None, None, :, :].to(
        device=x.device,
        dtype=x.dtype,
    )
    sin = sin[None, None, :, :].to(
        device=x.device,
        dtype=x.dtype,
    )

    rotated_1 = x1 * cos - x2 * sin
    rotated_2 = x2 * cos + x1 * sin

    return torch.cat(
        [rotated_1, rotated_2],
        dim=-1,
    )
