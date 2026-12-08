import torch
from torch import nn

from squid.model.v5_forge.attention.mla import MLAKVProjector
from squid.model.v5_forge.rope import (
    apply_rope,
    compute_cos_sin,
)


"""
整体流程就是
Q 拆分 
→ Latent KV / RoPE Key 
→ 历史拼接 
→ 显式上投影 
→ 内容/位置分数合并 
→ Mask 
→ V 加权 
→ out_proj 回到残差流

Latent KV 和共享 RoPE Key，只需要保存一份；Q 仍然可以有很多 Head，内容 K/V 也能在上投影时生成不同 Head 的版本。

MLA 里的“1”不是 Attention 只有一个 Head，而是 Cache 只保存一份共享的Latent KV 和 RoPE Key。
Q 仍然有 n_heads 个 Head，k_up / v_up 会从这份共享 Latent 中生成每个 Head 的内容 K / V。
因此这里不再需要 GQA 的 n_kv_heads 与 expand_kv：共享的是缓存表示，多头的是计算与输出。

不得不说MLA的思路真的太巧妙了，我一开始认为是类似lora 来降低 kv cache的空间，后面发现连W_key, W_value都给压进去了，再后来发现，特么得，MLA这货居然连头的概念都压缩进去。不得不说，这个思路很棒
"""
class V5MLAAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.emb_dim = int(cfg["emb_dim"])
        self.n_heads = int(cfg["n_heads"])
        self.qk_nope_head_dim = int(cfg["qk_nope_head_dim"])
        self.qk_rope_head_dim = int(cfg["qk_rope_head_dim"])
        self.v_head_dim = int(cfg["v_head_dim"])

        attention_bias = cfg.get("attention_bias", False)
        """
        这里突然发现，之前Attention里面的三剑客突然少了两个，W_key, W_value去哪里了。
        然后再次深入发现，MLA在设计之初，就已经把W_key和W_value 打碎成两个低秩矩阵了。刚开始觉得很难受，因为我的过去4个版本都会必然会有这三个矩阵
        但是我又从设计上挑不出来任何毛病(除了压缩损失和算力增加) 而且这种设计有一个很好的思路，让模型从训练开始就不再依赖原本高阶的W_key, W_value。
        而是让模型在训练过程中自主选择什么信息应该被保留，模型面临kv cache被压缩，需要在局限的场景下，学习如何不损失重要信息。
        因为我觉得这个方式很有用。但具体要用哪里现在想不起来。而且这种拆分，比起W_key 降维的好处在于，模型从出生就要学会降维和升维。也就是模型自己也要学会压缩损失。
        如果我的模型从训练开始，就是异构环境，那么就非常适合异构环境，而不是一个在同一集群下训练出来的模型，再去适配异构环境，要好的多！！！
        换而言之，环境的受限也是一种训练数据，需要模型自行学习和探索
        """
        self.q_proj = nn.Linear(self.emb_dim, self.n_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim), bias = attention_bias)
        self.out_proj = nn.Linear(self.n_heads * self.v_head_dim, self.emb_dim, bias = attention_bias)
        # 低秩的k_up, k_down, v_up, v_down类，用于替换W_key, W_value存在
        self.projector = MLAKVProjector(cfg)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(cfg["context_length"], cfg["context_length"], dtype = torch.bool), diagonal = 1),
            persistent = False,
        )

    def forward(self, x, past_kv = None, position_offset = None):
        batch_size, num_tokens, _ = x.shape
        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0].shape[2]
        if position_offset is None:
            position_offset = past_len

        # Q 拆成内容与位置两部分
        # x(B, T, D)  q_proj (D, n_heads * (qk_nope_head_dim + qk_rope_head_dim))
        # self.q_proj(x) -> (B, T, n_heads * (qk_nope_head_dim + qk_rope_head_dim))
        # view() -> (B, T, n_heads, qk_nope_head_dim + qk_rope_head_dim)
        queries = self.q_proj(x).view(
            batch_size, num_tokens, self.n_heads, self.qk_nope_head_dim + self.qk_rope_head_dim,
        )
        # 按照dim维度进行切割，区分位置通道和内容通道 q_nope, q_rope
        q_nope, q_rope = queries.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim = -1)
        # (B, T, H, D) -> (B, H, T, D) 这里的D是 qk_nope_head_dim + qk_rope_head_dim
        # q_nope (B, T, H, qk_nope_head_dim)
        q_nope = q_nope.transpose(1, 2)
        # (B, T, H, qk_rope_head_dim)
        q_rope = q_rope.transpose(1, 2)
        """
        gpt 红队发现的bug
        顺着你的注释，我还发现一个值得你亲手确认的点。
        当前代码里，`k_rope` 在 projector 里旋转了，`q_rope` 拆分、转置之后，直接参与了 position_scores。 
        我对照了 DeepSeek 的实现，位置分支的 Q 和 K 都要按各自的位置旋转。
        这里容易漏过常规验收，因为 shape 对得上，全量和增量也可能一致地漏掉 Q 侧旋转。
        一个很小的检查就能把它单独拎出来：固定 Q/K 内容，把两个位置一起平移，看看位置点积是否保持一致。
        """
        position_ids = torch.arange(
            position_offset, position_offset + num_tokens,
            device = x.device
        )
        cos, sin = compute_cos_sin(position_ids, self.projector.inv_freq,)
        q_rope = apply_rope(q_rope, cos, sin)


        # 通过x 计算 m4架构中的 queries = self.W_query(x).view(b, num_tokens, self.n_heads, self.head_dim),
        # keys = self.W_key(x).view(b, num_tokens, self.n_kv_heads, self.head_dim)
        # current 包括 "latent_kv": latent_kv：共享 Latent KV
        #             "k_nope": k_nope, 由 Latent KV 上投影生成的内容 K
        #             "k_rope": k_rope, 独立生成并施加 RoPE 的共享位置 Key
        #             "values": values, value不需要位置信息。values 是由 Latent KV 经过 v_up 上投影生成的 V
        # 逻辑 K = [内容 K_nope；位置 K_rope]
        # current 目前只代表当前这一次输入的 Token
        current = self.projector(x, position_offset = position_offset)
        # 共享 Latent KV
        # current_latent = current["latent_kv"] shape (B, T, kv_lora_rank)
        # 好狠啊，我突然反应过来，MLA居然是把K和V放在一个张量里面了。绝了
        current_latent = current["latent_kv"]
        # 独立生成并施加 RoPE 的共享位置 Key
        # current_k_rope.shape (B, 1, T, qk_rope_head_dim)
        # 这里的1 就是MLA的核心了，所有的Q K头共享同一套位置信息。1 运算的时候会广播到H
        current_k_rope = current["k_rope"]

        if past_kv is not None:
            # 这里就是和之前不同的地方，之前的past_kv其实内部是 [(keys, values), (keys, values)...]
            # 但是MLA把KV放在一个张量里面了，但k是需要区分位置通道和内容通道。所以这里的past_kv 变成了 [(past_latent_kv, past_k_rope)...]
            past_latent, past_k_rope = past_kv
            # 所以这里拼接的思路依然是处理 latent_all + current_latent 但是整体设计上和之前m4没有太大区别。m4只是拼接的是 cat(past_k, current_k)
            latent_all = torch.cat(
                [past_latent, current_latent],
                dim = 2
            )
            # 位置通道是独立的，所以需要独立处理
            k_rope_all = torch.cat(
                [past_k_rope, current_k_rope],
                dim = 2
            )
        else:
            latent_all = current_latent
            k_rope_all = current_k_rope
        # Cache只保存 Latent KV 和 共享Rope Key
        present_kv = (latent_all, k_rope_all)

        # 显式上投影全部Latent历史，得到内容 K V
        # latent_all.shape (B, T, kv_lora_rank) 这里有点模糊，说不清楚，我试试
        # latent_all 是 torch.cat([past_latent, current_latent], dim = 2)
        # past_latent.shape (B, 1, past_t, kv_lora_rank) current_latent (B, 1, new_t, kv_lora_rank)
        # latent_all.shape 就是 (B, 1, past_t + new_t, kv_lora_rank)
        # latent_all.squeeze(1) -> (B, past_t + new_t, kv_lora_rank)
        # past + current 的合并已经在前面的 torch.cat(dim=2) 完成了。squeeze(1) 不负责合并历史，它只是把共享 Head 维去掉，方便继续做 k_up / v_up
        latent_for_projection = latent_all.squeeze(1)
        # key_len = past_t + new_t
        key_len = latent_for_projection.shape[1]
        # 这里要做k_nope的升维动作了。k_up.shape (kv_lora_rank, n_heads * qk_nope_head_dim)
        # self.projector.k_up(latent_for_projection) shape 就是 (B, past_t + new_t, n_heads * qk_nope_head_dim)
        # view 把 n_heads * qk_nope_head_dim 拆分开 -> (B, past_t + new_t, n_heads, qk_nope_head_dim) view不改底层结构，只是一种不同维度的视图
        # view.transpose(1, 2) -> (B, n_heads, past_t + new_t, qk_nope_head_dim)
        k_nope = self.projector.k_up(latent_for_projection).view(
            batch_size, key_len, self.n_heads, self.qk_nope_head_dim
        ).transpose(1, 2)
        # 和上面同理
        # values.shape (B, n_heads, past_t + new_t, v_head_dim)
        values = self.projector.v_up(latent_for_projection).view(
            batch_size, key_len, self.n_heads, self.v_head_dim
        ).transpose(1, 2)

        #之前的分数计算是 queries @ key.transpose(-2, 1) 也就意味着之前的attent_scores 在这里需要 nope_score + rope_score
        # 但是因为key被拆分成 rope和nope两部分，所以这里分开计算
        content_scores = q_nope @ k_nope.transpose(-2, -1)
        # rope部分分数
        position_scores = q_rope @ k_rope_all.transpose(-2, -1)
        # 最终的attention_scores分数了
        attention_scores = (content_scores + position_scores) / (self.qk_nope_head_dim + self.qk_rope_head_dim) ** 0.5
        # > 1 意味着不是decode阶段，所以需要防止模型看到未来的信息，需要掩码
        if num_tokens > 1:
            mask = self.mask[past_len:past_len + num_tokens, :key_len,]
            attention_scores = attention_scores.masked_fill(mask, -torch.inf)

        attention_weights = torch.softmax(attention_scores.float(), dim = -1).to(dtype = x.dtype)

        context = attention_weights @ values
        # content (B, T, n_heads * v_head_dim) n_heads * v_head_dim 是att内部的子空间，不是外部的残差流
        context = context.transpose(1, 2).contiguous().view(
            batch_size, num_tokens, self.n_heads * self.v_head_dim
        )
        # 这里才是残差流的地方 最终形式依然是 (B, T, emb_dim)
        return self.out_proj(context), present_kv