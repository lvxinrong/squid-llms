import torch
import torch.nn.functional as F
from torch import nn

def selective_ssm_recurrent(x, A, delta, B, C, past_state = None):
    """
    最小 Selective SSM 递推。
    x：    [B, T, D]
    A：    [D]，要求为负值
    delta：[B, T, D]，要求为正值
    B：    [B, T, D]
    C：    [B, T, D]
    past_state：[B, D]
    """
    batch_size, num_tokens, state_dim = x.shape

    if past_state is None:
        h = x.new_zeros(batch_size, state_dim)
    else:
        h = past_state

    outputs = []

    for index in range(num_tokens):
        xt = x[:, index]
        delta_t = delta[:, index]
        B_t = B[:, index]
        C_t = C[:, index]

        # A 项：指数离散化，控制旧状态保留比例
        decay = torch.exp(delta_t * A)
        # B 项：使用 ΔB 近似，控制当前输入写入
        write = delta_t * B_t * xt

        h = decay * h + write
        yt = C_t * h
        outputs.append(yt)

    output = torch.stack(outputs, dim = 1)
    return output, h


class V5SelectiveSSM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb_dim = int(cfg["emb_dim"])
        self.state_dim = int(cfg.get("state_dim", self.emb_dim))

        if self.state_dim != self.emb_dim:
            raise ValueError("最小实现要求 state_dim == emb_dim")

        attention_bias = cfg.get("attention_bias", False)

        self.delta_proj = nn.Linear(
            self.emb_dim,
            self.state_dim,
            bias=attention_bias,
        )
        self.B_proj = nn.Linear(
            self.emb_dim,
            self.state_dim,
            bias=attention_bias,
        )
        self.C_proj = nn.Linear(
            self.emb_dim,
            self.state_dim,
            bias=attention_bias,
        )
        self.out_proj = nn.Linear(
            self.state_dim,
            self.emb_dim,
            bias=attention_bias,
        )

        # A = -exp(A_log)，始终为负
        self.A_log = nn.Parameter(
            torch.zeros(self.state_dim),
        )

    def forward(self, x, past_kv=None, position_offset=None):
        # 当前 Selective SSM 不使用 RoPE，position_offset 仅为统一接口保留
        A = -torch.exp(self.A_log)
        delta = F.softplus(self.delta_proj(x))
        B = self.B_proj(x)
        C = self.C_proj(x)

        output, h = selective_ssm_recurrent(
            x,
            A,
            delta,
            B,
            C,
            past_state=past_kv,
        )
        return self.out_proj(output), h