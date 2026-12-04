from torch import nn
from squid.model.v5_forge.attention import V5Attention
from squid.model.v5_forge.block import (
    RMSNorm,
    V5TransformerBlock,
)
from squid.model.v5_forge.moe_sparse import (
    SparseMiniMoEFFN,
    SwiGLUFFN,
)
from squid.model.v5_forge.mla_attention import V5MLAAttention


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

    def forward(self, x ,past_kv = None, use_cache = False, position_offset = None, return_router_info=False,):

        x = self.tok_emb(x)
        x = self.drop_emb(x)

        present = []
        router_infos = []

        for index, block in enumerate(self.trf_block):
            past = (
                past_kv[index]
                if past_kv is not None
                else None
            )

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

        x = self.final_norm(x)
        logits = self.out_head(x)

        if return_router_info:
            return (
                logits,
                present if use_cache else None,
                router_infos,
            )

        if use_cache:
            return logits, present
        return logits