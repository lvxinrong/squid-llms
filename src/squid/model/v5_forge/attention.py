import torch
from torch import nn
from squid.model.v5_forge.block import RMSNorm
from squid.model.v5_forge.rope import (
    apply_rope,
    compute_cos_sin,
    compute_inv_freq,
)

class V5Attention(nn.Module):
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

        self.q_norm = RMSNorm({"emb_dim": self.head_dim, "eps": cfg.get("eps", 1e-6)})
        self.k_norm = RMSNorm({"emb_dim": self.head_dim, "eps": cfg.get("eps", 1e-6)})

        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(cfg["context_length"], cfg["context_length"], dtype=torch.bool),
                diagonal=1,
            ),
            persistent=False,
        )

        self.register_buffer(
            "inv_freq",
            compute_inv_freq(self.head_dim, base = cfg.get("rope_theta", 10000.0)),
            persistent=False,
        )

    def expand_kv(self, x):
        if self.num_queries_per_kv == 1:
            return x

        batch_size, n_kv_heads, num_tokens, head_dim = x.shape

        x = x[:, :, None, :, :].expand(
            batch_size,
            n_kv_heads,
            self.num_queries_per_kv,
            num_tokens,
            head_dim,
        )

        return x.reshape(
            batch_size,
            self.n_heads,
            num_tokens,
            head_dim,
        )

    def forward(self, x, past_kv = None, position_offset = None):
        # x (B, T, D)
        batch_size, num_tokens, _ = x.shape
        # q (B, T, n_heads, D)
        queries = self.W_query(x).view(batch_size, num_tokens, self.n_heads, self.head_dim)
        # k,v (B, T, n_kv_heads, D)
        keys = self.W_key(x).view(batch_size, num_tokens, self.n_kv_heads, self.head_dim)
        values = self.W_value(x).view(batch_size, num_tokens, self.n_kv_heads, self.head_dim)

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        # q (B, n_heads, T, D)
        queries = queries.transpose(1, 2)
        # k, v (B, n_kv_heads, T, D)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0].shape[2]

        if position_offset is None:
            position_offset = past_len

        position_ids = torch.arange(position_offset, position_offset + num_tokens, device = x.device)
        cos, sin = compute_cos_sin(position_ids, self.inv_freq)

        # Q / K：决定“该看哪里” → 需要 RoPE
        # V：决定“取出什么内容” → 不需要 RoPE
        queries = apply_rope(queries, cos, sin)
        keys = apply_rope(keys, cos, sin)

        if past_kv is not None:
            past_key, past_values = past_kv
            keys = torch.cat([past_key, keys], dim = 2)
            values = torch.cat([past_values, values], dim = 2)

        present_kv = (keys, values)

        keys = self.expand_kv(keys)
        values = self.expand_kv(values)

        query_len = queries.shape[2]
        key_len = keys.shape[2]

        mask = None
        if query_len > 1:
            mask = self.mask[past_len:past_len + query_len, :key_len]
        # 这里是为了矩阵点积运算，需要把key.shape 从 (B, n_kv_heads, T, D) 转成 (B, n_kv_heads, D, T)
        attention_scores = queries @ keys.transpose(-2, -1) / (self.head_dim ** 0.5)

        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask, -torch.inf)

        attention_weights = torch.softmax(
            attention_scores.float(),
            dim=-1,
        ).to(dtype=queries.dtype)

        context = attention_weights @ values
        # 这里最后为什么不用emb_dim 是因为 GQA中 残差流不是 emb_dim。这里的emb_dim 只是针对词 -> token的嵌入维度了
        # 这里理解错了，残差流依然是emb_dim
        # 这里因为多头计算完之后，还需要通过一个out_proj 进行信息交流。因为out_proj的形状是 (n_heads * head_dim, emb_dim)
        # 所以经过out_proj 后的形状依然是 (batch_size, num_tokens, emb_dim)
        # 差点理解歪了，但是翻了一下，我的W_query声明中，最后一个维度依然是emb_dim. 要么 emb_dim == n_head * head_dim.要么就是残差流就是emb_dim.
        context = context.transpose(1, 2).contiguous().view(
            batch_size, num_tokens, self.n_heads * self.head_dim
        )
        return self.out_proj(context), present_kv
