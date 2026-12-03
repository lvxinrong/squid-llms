"""V5-A1 稀疏 MoE FFN。

先执行 Router / Top-K，再只计算被选中的 Token-Expert 组合。
不包含 SSD Offload、预取或融合 Kernel 优化。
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

class SparseMiniMoEFFN(nn.Module):
    supports_router_info = True

    def __init__(self, cfg):
        super().__init__()

        emb_dim = cfg["emb_dim"]
        ffn_dim = cfg["ffn_dim"]
        num_experts = cfg["num_experts"]
        top_k = cfg["top_k"]
        ffn_bias = cfg.get("ffn_bias", False)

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
    def forward(self, x, return_router_info=False):
        if x.ndim != 3:
            raise ValueError("输入必须是 [B, T, D] 三维张量")
        if x.shape[-1] != self.emb_dim:
            raise ValueError("输入最后一维必须等于 emb_dim")

        batch_size, num_tokens, emb_dim = x.shape
        #roter_logits.shape (B, T, num_experts)
        router_logits = self.router(x)
        # top_k_logits (B, T, top_k) 选中的topk专家的分数， top_k_indices (B, T, top_k) 选中topk专家在专家列表中的原始下标
        top_k_logits, top_k_indices = torch.topk(
            router_logits,
            self.top_k,
            dim=-1,
        )
        # (B, T, top_k) 这里top_k中是存放的每个k的权重概率
        top_k_weights = torch.softmax(
            top_k_logits.float(),
            dim=-1,
        ).to(dtype=x.dtype)

        # x.shape (B, T, D) x.reshape(-1, emb_dim) 这里等价于 x.reshape(batch_size * num_tokens, emb_dim)
        # -1代表自行推断，类似确定了最后一个维度是emb_dim. -1 这个位置维度由torch自行推算。
        flat_x = x.reshape(-1, emb_dim)
        # 和上面一样了，(B, T, top_k) -> (B * T, top_k)
        flat_indices = top_k_indices.reshape(-1, self.top_k)
        # 和上面一样了，(B, T, top_k) -> (B * T, top_k)
        # 三个张量使用了相同的展开顺序，所以第 i 行始终对应同一个 Token
        flat_weights = top_k_weights.reshape(-1, self.top_k)
        # 按照x的维度全部填0么。
        # 创建一个和flat_x形状相同的全零张量
        routed = flat_x.new_zeros((batch_size * num_tokens, emb_dim))
        # 遍历所有专家
        for expert_index, expert in enumerate(self.experts):
            # [B*T, K]，标记当前 Expert 出现在哪些 Token 的 Top-K 中
            # 这里应该选中标记，如果当前专家i的index和flat_indices一直，就是True
            # 但是expert_index 应该是一个标量，flat_indice是一个张量。
            # 张量的逐元素比较。expert_index 这个标量会广播到 flat_indices 的每个位置。
            # flat_indices.shape 是 (B*T, top_k) 这里 B*T 其实就是token的下标了，top_K 表示 当前token选中的专家了
            # 假设(B, T, top_k) 是 (2, 5, 2) 这里就是变成 (10, 2) 10是输入的两个批次中10个token。后面的2 就是每个token选中的专家下标。
            # 假设expert_index = 2。就寻找(10,2)中2里面所有下标有2的。
            # assignment_mask.shape 也就是 (B*T, top_k) 这个top_k 中就存放是True和False了。True表示选中，Flase表示没有选中
            assignment_mask = flat_indices == expert_index
            # 如果没有True 就跳过本次循环
            if not assignment_mask.any():
                continue
            """
            假设 assignment_mask是
            assignment_mask = tensor([
                [True, False],
                [False, True],
                [False, False],
            ])
            两个True的坐标是(0, 0), (1, 1)
            返回的两个一维张量。
            分别是 (0, 1), (0, 1) 
            token_indices 表示 第几个token
            slot_indices 该 Token 的 Top-K 中第几个位置。
            
            token_indices 哪些 Token 选中了当前 Expert
            slot_indices 当前 Expert 位于这些 Token 的 Top-K 第几个位置
            所以 token_indices 是(0, 1) 表示 下标是0和1的token选中了当前的专家。
                slot_indices 是(0, 1) 表示 下标是0的token选中的当前的专家位于top_k的第0个位置, 这个需要用来取对应选中top_k专家的权重。
                                          下标是1的token选中的当前专家位于tok_k的第1个位置
            """
            token_indices, slot_indices = assignment_mask.nonzero(as_tuple=True,)

            # flat_x (B * T, D)
            # index_select(0, token_indices) 表示沿着第0维度进行选择，其实就是token下标的维度，也就是 B * T
            # 第二个入参就是选择哪几个token token_indices 上面假设是(0, 1) 这里就是取0和1两个token的dim
            # token_indices 才决定要取这个轴上的哪些位置
            # expert_input.shape = [len(token_indices), D]
            expert_input = flat_x.index_select(
                0,
                token_indices,
            )
            # 让选中当前专家的token，经过当前专家
            expert_output = expert(expert_input)

            # flat_weights (B * T, top_k)
            # 所以这里是在取当前选中的专家，在每个token的专家权重中的值
            # weights：[len(token_indices), 1]
            # flat_weights[token_indices, slot_indices] 按照坐标逐对取值:
            # (token_indices[0], slot_indices[0])
            # (token_indices[1], slot_indices[1])
            # ...
            # 所以会得到一个[len(token_indices)]的一维向量，然后通过unsqueeze 扩展成 [len(token_indices), 1]
            weights = flat_weights[
                token_indices,
                slot_indices,
            ].unsqueeze(-1)

            # routed.shape(batch_size * num_tokens, emb_dim)
            # 这里就是，按照0这个维度，也就是 B * T 查找对应的token下标(也就是token_indices),在对应的位置上增加值 add 是累加，初始值是0
            # 加的值就是 expert_output 当前专家对每个token的输出结果 * 当前专家在每个token中的权重值
            # expert_output.shape (len(token_indices), emb_dim). weights.shape [len(token_indices), 1]
            # 广播，相当于逐位相乘，每个token的emb_dim * 每个token在当前专家权重中的值。
            routed = routed.index_add(
                0,
                token_indices,
                expert_output * weights,
            )
        # 形状整理，输入是 (B, T, D)
        # routed 的结果是 (B*T, D)
        # reshape 就拆成 (B, T, D)
        routed = routed.reshape(
            batch_size,
            num_tokens,
            emb_dim,
        )
        # 共享专家每个token都需要经过
        output = self.shared_expert(x) + routed

        if return_router_info:
            return output, {
                "router_logits": router_logits,
                "top_k_indices": top_k_indices,
            }

        return output
