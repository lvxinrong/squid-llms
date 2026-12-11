import torch
import torch.nn.functional as F
from torch import nn

from squid.model.v5_forge.block import RMSNorm
from squid.model.v5_forge.rope import (
    apply_rope,
    compute_cos_sin,
    compute_inv_freq,
)


def positive_feature(x):
    return F.elu(x) + 1

def linear_attention_direct(q, k, v, eps = 1e-6):
    """直接计算 T × T 分数，用作正确性参照。"""
    q = positive_feature(q)
    k = positive_feature(k)

    #q (B, H, T, D)
    #k (B, H, T, D)
    #v (B, H, T, Dv)
    scores = q @ k.transpose(-2, -1)
    num_tokens = q.shape[-2]

    causal_mask = torch.triu(
        torch.ones(
            num_tokens,
            num_tokens,
            dtype=torch.bool,
            device=q.device,
        ),
        diagonal=1,
    )

    # 线性核没有softmax，未来位置直接设置成0
    scores = scores.masked_fill(causal_mask, 0.0)
    numerator = scores @ v
    denominator = scores.sum(dim=-1, keepdim=True)

    return numerator / (denominator + eps)

def linear_attention_recurrent(q, k, v, eps=1e-6, past_state=None,):
    """逐个 Token 更新固定状态，并返回最终状态。"""
    """逐 Token 更新状态，可从上一次状态继续计算。"""
    q = positive_feature(q)
    k = positive_feature(k)

    batch_size, n_heads, num_tokens, head_dim = q.shape
    value_dim = v.shape[-1]

    if past_state is None:
        S = q.new_zeros(
            batch_size,
            n_heads,
            head_dim,
            value_dim,
        )
        z = q.new_zeros(
            batch_size,
            n_heads,
            head_dim,
        )
    else:
        S, z = past_state


    outputs = []

    for index in range(num_tokens):
        kt = k[:, :, index]       # [B, H, D]
        vt = v[:, :, index]       # [B, H, Dv]
        qt = q[:, :, index]       # [B, H, D]

        # 外积累加：[B,H,D,1] × [B,H,1,Dv]
        S = S + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        z = z + kt

        numerator = (
            qt.unsqueeze(-2) @ S
        ).squeeze(-2)
        denominator = (qt * z).sum(
            dim=-1,
            keepdim=True,
        )

        yt = numerator / (denominator + eps)
        outputs.append(yt)

    output = torch.stack(outputs, dim=2)
    return output, (S, z)


class V5LinearAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = int(cfg["n_heads"])
        self.n_kv_heads = int(cfg["n_kv_heads"])
        self.emb_dim = int(cfg["emb_dim"])
        self.head_dim = int(cfg["head_dim"])

        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads 必须能被 n_kv_heads 整除")

        self.num_queries_per_kv = self.n_heads // self.n_kv_heads

        attention_bias = cfg.get("attention_bias", False)

        self.W_query = nn.Linear(self.emb_dim, self.n_heads * self.head_dim, bias=attention_bias)
        self.W_key = nn.Linear(self.emb_dim, self.n_kv_heads * self.head_dim, bias=attention_bias)
        self.W_value = nn.Linear(self.emb_dim, self.n_kv_heads * self.head_dim, bias=attention_bias)

        self.out_proj = nn.Linear(self.n_heads * self.head_dim, self.emb_dim, bias=attention_bias)

        self.q_norm = RMSNorm({
            "emb_dim": self.head_dim,
            "eps": cfg.get("eps", 1e-6),
        })
        self.k_norm = RMSNorm({
            "emb_dim": self.head_dim,
            "eps": cfg.get("eps", 1e-6),
        })

        self.register_buffer(
            "inv_freq",
            compute_inv_freq(
                self.head_dim,
                base=cfg.get("rope_theta", 10000.0),
            ),
            persistent=False,
        )
    # 这里先不考虑mla的实现，这里没有必要考虑mla的实现了吧，都线性了，再mla，丢的更多了
    def expand_kv(self, x):
        if self.num_queries_per_kv == 1:
            return x

        batch_size, n_kv_heads, num_tokens, head_dim = x.shape

        return x[:, :, None, :, :].expand(
            batch_size,
            n_kv_heads,
            self.num_queries_per_kv,
            num_tokens,
            head_dim,
        ).reshape(
            batch_size,
            self.n_heads,
            num_tokens,
            head_dim,
        )

    def forward(self, x, past_kv=None, position_offset=None):
        batch_size, num_tokens, _ = x.shape

        if past_kv is None:
            past_state = None
            past_position = 0
        else:
            past_S, past_z, past_position = past_kv
            past_state = (past_S, past_z)

        if position_offset is None:
            position_offset = past_position
        # x (B, T, D) @ (D, n_heads * head_dim)
        queries = self.W_query(x).view(batch_size, num_tokens, self.n_heads, self.head_dim)
        keys = self.W_key(x).view(batch_size, num_tokens, self.n_kv_heads, self.head_dim)
        values = self.W_value(x).view(batch_size, num_tokens, self.n_kv_heads, self.head_dim)

        queries = self.q_norm(queries).transpose(1, 2)
        keys = self.k_norm(keys).transpose(1, 2)
        values = values.transpose(1, 2)

        position_ids = torch.arange(
            position_offset,
            position_offset + num_tokens,
            device=x.device,
        )
        cos, sin = compute_cos_sin(
            position_ids,
            self.inv_freq,
        )
        queries = apply_rope(queries, cos, sin)
        keys = apply_rope(keys, cos, sin)

        keys = self.expand_kv(keys)
        values = self.expand_kv(values)

        context, (S, z) = linear_attention_recurrent(queries, keys, values, past_state=past_state)

        present_kv = (S, z, position_offset + num_tokens)

        context = context.transpose(1, 2).contiguous().view(
            batch_size, num_tokens, self.n_heads * self.head_dim
        )

        return self.out_proj(context), present_kv