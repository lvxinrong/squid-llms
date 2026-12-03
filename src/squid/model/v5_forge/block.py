import torch
from torch import nn

"""
    x 进入
    → x.float()
    → 平方、均值、rsqrt、scale 都使用 FP32
    → 归一化结果转回 input_dtype
    
    这样可以兼顾：
        中间计算的数值范围与稳定性；
        外部混合精度链路的类型一致性。
"""
class RMSNorm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.eps = cfg.get("eps", 1e-6)
        self.scale = nn.Parameter(
            torch.ones(cfg["emb_dim"])
        )

    def forward(self, x):
        input_dtype = x.dtype
        x_float = x.float()

        mean_square = x_float.pow(2).mean(
            dim=-1,
            keepdim=True,
        )
        output = (
            x_float
            * torch.rsqrt(mean_square + self.eps)
            * self.scale.float()
        )
        return output.to(dtype=input_dtype)


class V5TransformerBlock(nn.Module):
    def __init__(self, cfg, attention, ffn):
        super().__init__()
        self.att = attention
        self.ffn = ffn

        self.norm1 = RMSNorm(cfg)
        self.norm2 = RMSNorm(cfg)

        self.drop_shortcut = nn.Dropout(cfg.get("drop_rate", 0.0))


    def forward(self, x, past_kv = None, position_offset = None, return_router_info=False,):

        shortcut = x
        x = self.norm1(x)
        x, present_kv = self.att(x, past_kv = past_kv, position_offset = position_offset)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)

        if return_router_info and getattr(
                self.ffn,
                "supports_router_info",
                False,
        ):
            x, router_info = self.ffn(
                x,
                return_router_info=True,
            )
        else:
            x = self.ffn(x)
            router_info = None

        x = self.drop_shortcut(x)
        x = x + shortcut

        if return_router_info:
            return x, present_kv, router_info

        return x, present_kv
