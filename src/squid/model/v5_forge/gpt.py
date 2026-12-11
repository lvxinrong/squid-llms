from torch import nn
from squid.model.v5_forge.attention.attention import V5Attention
from squid.model.v5_forge.block import (
    RMSNorm,
    V5TransformerBlock,
)
from squid.model.v5_forge.moe.moe_sparse import (
    SparseMiniMoEFFN,
    SwiGLUFFN,
)
from squid.model.v5_forge.attention.mla_attention import V5MLAAttention
from squid.model.v5_forge.mtp.mtp import V5MTPModule
from squid.model.v5_forge.attention.linear_attention import (
    V5LinearAttention,
)
from squid.model.v5_forge.attention.gated_delta import (
    V5GatedDeltaAttention,
)
from squid.model.v5_forge.attention.selective_ssm import (
    V5SelectiveSSM,
)



MODEL_V5_DEFAULT_CONFIG = {
    "vocab_size": 151936,
    "emb_dim": 1024,
    "ffn_dim": 3072,
    "n_heads": 16,
    "n_kv_heads": 8,
    "n_layers": 28,
    "head_dim": 128,
    "num_experts": 4,
    "top_k": 2,
    "rope_theta": 1000000.0,
    "eps": 1e-6,
    "attention_bias": False,
    "drop_rate": 0.0,
    "context_length": 1024,
    "ffn_bias": False,
    "tie_word_embeddings": True,
    "ffn_type": "moe",
    "attention_type": "gqa",
    "mtp_enabled": False,
}

def make_ffn(cfg):
    ffn_type = cfg.get("ffn_type", "moe")

    if ffn_type == "moe":
        return SparseMiniMoEFFN(cfg)

    if ffn_type == "dense":
        return SwiGLUFFN(
            emb_dim=cfg["emb_dim"],
            ffn_dim=cfg["ffn_dim"],
            bias=cfg.get("ffn_bias", False),
        )

    raise ValueError(f"未知 ffn_type: {ffn_type}")

def make_attention(cfg):
    attention_type = cfg.get("attention_type", "gqa")

    if attention_type == "gqa":
        return V5Attention(cfg)

    if attention_type == "mla":
        return V5MLAAttention(cfg)

    if attention_type == "linear":
        return V5LinearAttention(cfg)

    if attention_type == "gated_delta":
        return V5GatedDeltaAttention(cfg)

    if attention_type == "selective_ssm":
        return V5SelectiveSSM(cfg)


    raise ValueError(f"未知 attention_type: {attention_type}")

class GPTModelV5(nn.Module):
    supports_position_offset = True

    def __init__(self, cfg = None):
        super().__init__()
        cfg = {
            **MODEL_V5_DEFAULT_CONFIG,
            **(cfg or {}),
        }

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_block = nn.Sequential(
            *[V5TransformerBlock(cfg, attention=make_attention(cfg), ffn=make_ffn(cfg)) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        if cfg.get("tie_word_embeddings", False):
            self.out_head.weight = self.tok_emb.weight

        self.mtp = V5MTPModule(cfg) if cfg.get("mtp_enabled", False) else None


    def forward_features(self, x, past_kv=None, position_offset=None, return_router_info=False):
        """跑完主干所有 block，返回 final_norm 之前的 hidden。"""
        x = self.tok_emb(x)
        x = self.drop_emb(x)

        present = []
        router_infos = []

        for index, block in enumerate(self.trf_block):
            past = past_kv[index] if past_kv is not None else None

            if return_router_info:
                x, present_kv, router_info = block(
                    x,
                    past_kv=past,
                    position_offset=position_offset,
                    return_router_info=True,
                )
                if router_info is not None:
                    router_infos.append(router_info)
            else:
                x, present_kv = block(
                    x,
                    past_kv=past,
                    position_offset=position_offset,
                )

            present.append(present_kv)

        return x, present, router_infos

    def forward(self, x, past_kv=None, use_cache=False, position_offset=None, return_router_info=False):
        hidden, present, router_infos = self.forward_features(
            x,
            past_kv=past_kv,
            position_offset=position_offset,
            return_router_info=return_router_info,
        )
        logits = self.out_head(self.final_norm(hidden))

        if return_router_info:
            return (logits, present if use_cache else None, router_infos)
        if use_cache:
            return logits, present
        return logits

    def mtp_logits(self, input_ids, hidden):
        """训练侧入口：hidden 来自 forward_features（final_norm 之前）。"""
        if self.mtp is None:
            raise RuntimeError("MTP 未启用：cfg['mtp_enabled'] 必须为 True")
        if input_ids.shape[1] < 3:
            raise ValueError("MTP 需要至少 3 个 token")

        mtp_logits, _ = self.mtp(
            hidden[:, :-2],  # h_0 .. h_{T-3}
            input_ids[:, 1:-1],  # ids[1] .. ids[T-2]
            self.tok_emb,
            self.final_norm,
            self.out_head,
        )
        return mtp_logits

    def forward_train(self, input_ids):
        hidden, _, router_infos = self.forward_features(input_ids, return_router_info=True)
        logits = self.out_head(self.final_norm(hidden))
        mtp_logits = (
            self.mtp_logits(input_ids, hidden)
            if self.mtp is not None
            else None
        )
        return logits, mtp_logits, router_infos
