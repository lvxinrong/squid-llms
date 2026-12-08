"""
C1 最小 MTP（Multi-Token Prediction）训练侧模块。
只做一件事：在主干隐状态 h_t 之上，再吃进 ids[t+1] 的 embedding，
预测 ids[t+2]。默认关闭，关闭时主模型结构、参数与输出完全不变。
"""
import torch
from torch import nn
from squid.model.v5_forge.attention.attention import V5Attention
from squid.model.v5_forge.block import RMSNorm, V5TransformerBlock
from squid.model.v5_forge.moe.moe_sparse import SwiGLUFFN
"""
训练侧，我对 MTP 的理解
没有 MTP 之前：给定 prefill，拿到当前位置的 hidden，经过 final_norm + out_head 得到 next-token 的 logits，再由 generate（argmax / 采样）得到 next-token。
加入 MTP 之后，必须先掌握一个概念：next-token 是由当前 token 的 hidden 决定的。
假设训练侧给定 token 序列 (10, 11, 12)。
位置 10 的 hidden（记作 h_10）出来之后，主路径照常进行：h_10 → final_norm → out_head → logits → 预测 11。这是主任务，照旧算 task_loss，一步都不变。
与此同时，MTP 并行地做另一件事：把 h_10 和 token 11 的 embedding 融合成一个新的张量，可以理解为用 h_10 + t_11 去近似 h_11。
为什么要近似：真正的 h_11 需要把 token 11 喂进主干、从头跑一遍全部 trf 层才能拿到（h_10 和 h_11 是同一序列两个并列位置的表示，不是 h_10 继续往下流）。而要预测 12，就必须有一个"含 11 信息"的表示。此刻手里只有 h_10 和标准答案 11，所以只能拿 h_10 + t_11 造一个近似。
怎么造，就是 MTP 要学的东西：h_10 和 t_11 的信息都给你了，你来学会预测 t_12。
到这里，"草稿"的意味才真正出来：预测 next-token 是主干那几十层 trf_block 的活；MTP 学的是"用当前 hidden + next token，去预测 next-next token"。
如果想一次多猜几个 token（多深度）：第 2 个草稿吃第 1 个草稿的输出 + t_12，预测 t_13，一层一层套下去。这和现在的单层实现不同——现在各行独立用主干的 h_t，不串。多深度需要独立权重或共享权重递归；采纳率未知，必须实测。
"""
class V5MTPModule(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb_dim = int(cfg["emb_dim"])

        """
        enorm 和 hnorm 的作用是：把两个来源不同、尺度不同的向量拉到同一个量级，再让 eh_proj 去学怎么混合它们。如果只用一个 norm、或者不 norm，MTP 头会退化成主模型的一个额外层，失去"利用下一个 token 的 embedding"这个核心机制。
        """
        self.enorm = RMSNorm(cfg)
        self.hnorm = RMSNorm(cfg)

        self.eh_proj = nn.Linear(2 * self.emb_dim, self.emb_dim, bias=False)

        # mtp本身的trf block块，只有一层
        self.block = V5TransformerBlock(cfg, attention = V5Attention(cfg), ffn = SwiGLUFFN(emb_dim = self.emb_dim, ffn_dim = cfg["ffn_dim"], bias = cfg.get("ffn_bias", False)))

    """
    训练侧，个人对于MTP的理解
    没有mpt之前，我们的路径应该是根据prefill的内容，拿到next-token的hidden流 然后再经过这个hidden流 经过 final_norm + out_head 就得到了next-token的logits,之后就可以通过generate + logits 得到next-token
    加入了mtp之后，这里有个必须要掌握的概念，next-token是来自于之前的hidden。
    假设我们要在训练侧模拟生成 token列表是 (10,11,12)
    我们在10的前置hidden出来后，先不继续后续的final_norm + out_head + generate这一套了。我们用10的前置hidden + 11token信息 融合成一个新的张量，我这里理解为用h_10 + t_11来模拟了h_11
    (为什么要模拟，因为真正意义上的h11是要h_10再经过整个trf_block层之后才能拿到。但是记得前面说过的必要的概念么，next-token是依赖于当前token的hidden)
    所以要预测12就必须有h_11 但是我们手里此刻只有h_10和标准答案(10,11,12) 那我们只能说拿h_10 + t_11 来造一个h_11 当然怎么造是你模型的时候，也就是mtp需要学习的内容。类似说我已经把h_10和t_11的信息都告诉你了，你来学习如何生成h_12。
    所以我理解 (假设需要一次预测多个token，按照我的这个理解，增加MTPModule，按照上面的逻辑，一层一层套下去，但是采纳率就不得而知了)
    
    所以这里草稿的意味才真正意义上的出来了。并不是说拿到当前token去预测下一个token，这是那40层trf_block应该干的活。而mtp需要学习的是用当前token去预测next-next-token。
    """
    def forward(self, hidden, next_ids, tok_emb, final_norm, out_head, past_kv=None, position_offset=None):
        """
        hidden   (B, S, D)：主干 final_norm 之前的 h_t
        next_ids (B, S)   ：ids[t+1]
        返回     (logits, present_kv)：
            logits     (B, S, V)：第 t 行预测 ids[t+2]
            present_kv MTP block 自己的 KV，推理时必须保留
        """
        e = self.enorm(tok_emb(next_ids))
        h = self.hnorm(hidden)

        x = self.eh_proj(torch.cat([e, h], dim = -1))
        # past_kv = None 位置从0开始，query_len > 1 内部因果mask生效
        # RoPE 位置规则：MTP 第 t 行的位置 = 它所用 h 的主序列位置。
        # 训练时 MTP 行 t 用 h_t，所以位置就是 t；
        # 推理时传 position_offset = h_last 的主位置。
        # 注意：MTP 行 t 的"内容"装的是 ids[t+1]（错后一位），
        #      但"位置编号"跟的是 h，两者不要混。
        x, present_kv = self.block(x, past_kv=past_kv, position_offset=position_offset)
        return out_head(final_norm(x)), present_kv

