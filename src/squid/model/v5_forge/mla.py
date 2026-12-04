import torch
from torch import nn

from squid.model.v5_forge.rope import (
    apply_rope,
    compute_cos_sin,
    compute_inv_freq,
)

class MLAKVProjector(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.emb_dim = int(cfg["emb_dim"])
        self.n_heads = int(cfg["n_heads"])
        # Latent KV 的压缩宽度, Latent KV 有多少个特征通道，也就是 Cache 中压缩表示的大小
        self.kv_lora_rank = int(cfg["kv_lora_rank"])
        # qk_nope_head_dim：不参与 RoPE 的 Q/K 内容维度
        self.qk_nope_head_dim = int(cfg["qk_nope_head_dim"])
        # 专门承载 RoPE 的 Q/K 位置维度
        self.qk_rope_head_dim = int(cfg["qk_rope_head_dim"])
        # 每个 Head 的 V 输出维度
        self.v_head_dim = int(cfg["v_head_dim"])

        self.kv_down = nn.Linear(self.emb_dim, self.kv_lora_rank, bias=False)

        self.k_up = nn.Linear(self.kv_lora_rank, self.n_heads * self.qk_nope_head_dim, bias=False)

        self.v_up = nn.Linear(self.kv_lora_rank, self.n_heads * self.v_head_dim, bias=False)

        self.k_rope_proj = nn.Linear(self.emb_dim, self.qk_rope_head_dim, bias=False)

        self.register_buffer(
            "inv_freq",
            compute_inv_freq(
                self.qk_rope_head_dim,
                base=cfg.get("rope_theta", 10000.0),
            ),
            persistent=False,
        )

    def forward(self, x, position_offset=None):
        if x.ndim != 3:
            raise ValueError("输入必须是 [B, T, D]")
        if x.shape[-1] != self.emb_dim:
            raise ValueError("输入最后一维必须等于 emb_dim")

        batch_size, num_tokens, _ = x.shape

        if position_offset is None:
            position_offset = 0

        # self.kv_down(x)  (B, T, D) -> (B, T, R) 这里的R是 kv_lora_rank
        # self.kv_down(x).unsqueeze(1) (B, T, R) -> (B, 1, T, R)
        # 也就是把每个 Token 的 16 维输入表示，投影成 4 维 Latent 表示。
        latent_kv = self.kv_down(x).unsqueeze(1)

        # self.k_up(latent_kv.squeeze(1)) (B, 1, T, R) -> (B, T, R) -> (B, T, n_heads * qk_nope_head_dim)
        # .view -> (B, T, n_heads, qk_nope_head_dim)
        # transpose(1, 2) -> (B, n_heads, T, qk_nope_head_dim)
        # 这里应该是生成不参与 RoPE 的内容 K， 参与rope的head_dim 部分 也就是 qk_nope_head_dim
        k_nope = self.k_up(latent_kv.squeeze(1)).view(
            batch_size,
            num_tokens,
            self.n_heads,
            self.qk_nope_head_dim,
        ).transpose(1, 2)

        # self.v_up(latent_kv.squeeze(1)) (B, 1, T, R) -> (B, T, R) -> (B, T, self.n_heads * self.v_head_dim)
        # v_up (R, self.n_heads * self.v_head_dim)
        # .view (B, T, self.n_heads * self.v_head_dim) -> (B, T, n_heads, v_head_dim)
        # transpose (B, n_heads, T, v_head_dim)
        # v_up 的作用是把共享的 Latent KV 投影成每个 Head 的 V。
        # 从 Latent KV 生成每个 Head 的 V。
        values = self.v_up(latent_kv.squeeze(1)).view(
            batch_size,
            num_tokens,
            self.n_heads,
            self.v_head_dim,
        ).transpose(1, 2)

        position_ids = torch.arange(
            position_offset,
            position_offset + num_tokens,
            device=x.device,
        )

        cos, sin = compute_cos_sin(
            position_ids,
            self.inv_freq,
        )

        # 独立的共享 RoPE Key：[B, 1, T, qk_rope_head_dim]
        # k_rope_proj (D, qk_rope_head_dim) x.shape (B, T, D)
        # self.k_rope_proj(x) -> (B, T, qk_rope_head_dim) -> (B, 1, T, qk_rope_head_dim)
        k_rope = self.k_rope_proj(x).unsqueeze(1)
        # (B, 1, T, qk_rope_head_dim) -> (B, 1, T, qk_rope_head_dim)
        k_rope = apply_rope(k_rope, cos, sin)

        return {
            "latent_kv": latent_kv,
            "k_nope": k_nope,
            "values": values,
            "k_rope": k_rope,
        }

