import torch
from torch import nn


class SwiGLUFFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.gate_proj = nn.Linear(cfg["emb_dim"], cfg["ffn_dim"], bias = cfg.get("ffn_bias", False))
        self.up_proj = nn.Linear(cfg["emb_dim"], cfg["ffn_dim"], bias = cfg.get("ffn_bias", False))
        self.down_proj = nn.Linear(cfg["ffn_dim"], cfg["emb_dim"], bias = cfg.get("ffn_bias", False))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down_proj(
            self.act(self.gate_proj(x)) * self.up_proj(x)
        )

class SwiGLUFFN2(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.gate_proj = nn.Linear(cfg["emb_dim"], cfg["ffn_dim"], bias = cfg.get("ffn_bias", False))
        self.up_proj = nn.Linear(cfg["emb_dim"], cfg["ffn_dim"], bias = cfg.get("ffn_bias", False))
        self.down_proj = nn.Linear(cfg["ffn_dim"], cfg["emb_dim"], bias = cfg.get("ffn_bias", False))
        self.act = nn.SiLU()

        half = cfg["ffn_dim"] // 2
        # (emb_dim, ffn_dim // 2)
        self.gate_proj_1 = self.gate_proj[:half, :]
        # (emb_dim, ffn_dim // 2)
        self.up_proj_1 = self.up_proj[:half, :]
        # (ffn_dim // 2, emb_dim)
        self.down_proj_1 = self.down_proj[:, :half]
        # (emb_dim, ffn_dim // 2)
        self.gate_proj_2 = self.gate_proj[half:, :]
        # (emb_dim, ffn_dim // 2)
        self.up_proj_2 = self.up_proj[half:, :]
        # (ffn_dim // 2, emb_dim)
        self.down_proj_2 = self.down_proj[:, half:]

    def forward(self, x):
        down_value_1 = self.foward_1(x)
        down_value_2 = self.foward_2(x)
        down_value = down_value_1 + down_value_2
        return down_value

    def foward_1(self, x):
        return self.down_proj_1(
            # x = (1, 1024)
            # self.gate_proj_1(x)) (1, 1024) @ (1024, 2048)  -> (1, 2048)
            # self.up_proj_1(x) (1, 1024) @ (1024, 2048) -> (1, 2048)
            # self.act(self.gate_proj_1(x)) * self.up_proj_1(x)  (1, 2048) * (1, 2048) -> (1, 2048)
            self.act(self.gate_proj_1(x)) * self.up_proj_1(x)
            # down_proj_1((1, 2048)) -> (1, 2048) * (2048, 1024) -> (1, 1024)
        )
    def foward_2(self, x):
        return self.down_proj_2(
            self.act(self.gate_proj_2(x)) * self.up_proj_2(x)
        )


