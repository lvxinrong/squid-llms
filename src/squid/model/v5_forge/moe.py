"""V5-A0 最小 MoE FFN 语义验证。

当前实现计算全部专家，再按 Top-K 收集输出。
只用于验证路由、形状与合并语义，不代表稀疏执行或性能优化。
"""
import torch
from torch import nn

class SwiGLUFFN(nn.Module):
    def __init__(self, emb_dim, ffn_dim, bias=False):
        super().__init__()
        self.gate_proj = nn.Linear(emb_dim, ffn_dim, bias=bias)
        self.up_proj = nn.Linear(emb_dim, ffn_dim, bias=bias)
        self.down_proj = nn.Linear(ffn_dim, emb_dim, bias=bias)
        self.act = nn.SiLU()


    def forward(self, x):
        return self.down_proj(
            self.act(self.gate_proj(x)) * self.up_proj(x)
        )


class MiniMoEFFN(nn.Module):
    def __init__(self, emb_dim, ffn_dim, num_experts, top_k, ffn_bias=False):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts 必须大于等于 1")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k 必须位于 1 到 num_experts 之间")

        self.emb_dim = emb_dim
        self.num_experts = num_experts
        self.top_k = int(top_k)
        self.router = nn.Linear(emb_dim, num_experts, bias=False)

        self.experts = nn.ModuleList([
            SwiGLUFFN(emb_dim = emb_dim, ffn_dim = ffn_dim, bias = ffn_bias) for _ in range(num_experts)
        ])

        self.shared_expert = SwiGLUFFN(emb_dim = emb_dim, ffn_dim = ffn_dim, bias = ffn_bias)
    # x.shape (B, T, D)
    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("输入必须是 [B, T, D] 三维张量")
        if x.shape[-1] != self.emb_dim:
            raise ValueError("输入最后一维必须等于 emb_dim")

        _, _, emb_dim = x.shape
        # (B, T, num_experts) 首先让x经过router，确定每个token需要经过的专家，router.shape 是 (D, num_experts)
        # (B, T, D)  @ (D, num_experts) -> (B, T, num_experts)
        router_logits = self.router(x)
        # torch topk 应该是会返回两个张量
        # values: 最大的K个分数，top_k_logits, indices: 这些分数原来的所在的位置，也就是专家编号。 top_k_indices.
        # 所以 top_k_logits 是 router_logits 也就是(B, T, num_experts)中挑选出来分数最高的topk个专家的分数。
        # top_k_indices 就是最高topk个分数在原始位置信息 (就是arrayList的i)
        # top_k_logits：[B, T, K] → 每个 Token 选中的 K 个专家分数
        # top_k_indices：[B, T, K] → 这些分数对应的专家编号
        top_k_logits, top_k_indices = torch.topk(
            router_logits,
            self.top_k,
            dim = -1
        )
        # 根据专家的分数进行归一化，得到一个 合=1，都是正数的张量。(这里就可以理解为，每个专家的占比了)
        # top_k_weights.shape (B, T, K)
        top_k_weights = torch.softmax(top_k_logits.float(), dim=-1).to(dtype=x.dtype)

        # 这就是x经过每个专家了。
        # x.shape (B, T, D) @ expert.shape(D, ffn_dim) -> (B, T, ffn_dim) -> (B, T, D) -> (B, T, D)
        # 所以这里就是 x 经过所有专家，得到多个 (B, T, D) 所以这里需要堆叠起来，最终shape 就是 (B, T, E, D) dim =2 就是专家这个维度，相当于一个专家的dim一行
        # (T, E, D)的含义就是 每个token经过所选的多个专家之后的D。
        # (B, T, E, D)
        # torch.stack() 的作用是：把多个形状相同的张量叠在一起，并新增一个维度。
        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts], dim = 2
        )
        # 选中专家的索引值，
        # [B, T, K]
        # → unsqueeze(-1)
        # [B, T, K, 1]
        # → expand(-1, -1, -1, D)
        # [B, T, K, D]
        gather_indices = top_k_indices.unsqueeze(-1).expand(-1, -1, -1, emb_dim)
        # 选中的专家的输出 从 expert_outputs中 挑选出已选中的专家的输出结果
        # (B, T, topk, D) 也就是从每个 Token 的 4 份专家输出中，取出 Top-K 选中的那 2 份完整的 256 维向量。
        selected_outputs = expert_outputs.gather(2, gather_indices)
        # (B, T, topk, D)  * (B, T, K, 1)  广播 相当于选中的结果输出 分别乘以每个选中专家的权重 得到结果
        routed = (selected_outputs * top_k_weights.unsqueeze(-1)).sum(dim = 2)
        # 所有token都需要经过共享专家
        shared = self.shared_expert(x)
        # 结果合并，每个专家的dim + 共享专家的dim  逐位相加，不改变shape
        return shared + routed