import torch
import torch.nn.functional as F
from torch import nn


"""
在 Gated DeltaNet 里，L2 归一化还关系到 Delta 更新的稳定性：
它让 k.T @ k 的行为更可控，使 beta 更直接地决定定向纠错步长，而不只是替代标准 Attention 的缩放因子。
举例:
    q = k = [3, 4]，dk = 2
    q @ k.T / sqrt(2) = 25 / sqrt(2)
    L2 归一化后 
    q @ k.T = 1

"""
def gated_delta_recurrent(q, k, v, alpha, beta, past_state=None):
    """
    最小 Gated Delta Rule
    q k  (B, H, T, Dk)
    v   (B, H, T, Dv)
    alpha/beta (B, H, T)  每个 head、每个 Token 一个门控值
    past_state (B, H , Dk, Dv)
    """
    # q.shape (B, H, T, Dk)
    # 为什么要按照-1 也就是Dk维度归一化
    # 对每一个 Token、每一个 Head 的最后一维向量，分别做 L2 归一化
    q = F.normalize(q, dim = -1)
    # k.shape (B, H ,T Dk)
    # 假设 k = =[3, 4] 它的L2 范数是 sqrt (3*3 + 4 * 4) = 5
    # 归一化后: k = [3/5, 4/5]
    # 其实就用来 控制点积的数值尺度 这里我理解就是之前的代码中 要 score = (q @ k.T) / sqrt(dk)
    k = F.normalize(k, dim = -1)

    batch_size, n_heads, num_tokens, key_dim = k.shape
    value_dim = v.shape[-1]

    # S.shape (B, H, Dk, Dv)
    if past_state is None:
        S = k.new_zeros(batch_size, n_heads, key_dim, value_dim)
    else:
        S = past_state

    outputs = []

    for index in range(num_tokens):
        # qt.shape (B, H, Dk)
        # 这里理解出现偏差了
        # 因为index是整数索引,会删除掉被索引的那个维度。所以 这里 qt = q[:, :, index] 就会变成 (B, H, Dk)
        # 有点类似 Java中的 list.get(i) 取出来之后，i的那一列维度就没有必要了，相当于我从 (B, H, T, Dk)中取了T中某一行数据，也就是 (B, H, Dk)
        qt = q[:, :, index]
        # kt.shape (B, H, Dk)
        kt = k[:, :, index]
        # vt.shape (B, H, Dv)
        vt = v[:, :, index]
        # (B, H, T)  (B, H, 1, 1) 最后这个1应该是-2的那个位置的值
        # 这里也理解错了，alpha[:, :, index] 的shape是 (B, H, T) -> (B, H)
        # 然后在经过view view不改变底层数据，只返回具有新形状的视图，只是一种视图上的改变。
        # alpha_t.shape 就会变成 (B, H, 1, 1) 其实含义也能理解，就是某一行token的alpha值
        alpha_t = alpha[:, :, index].view(batch_size, n_heads, 1, 1)
        # beta同理
        beta_t = beta[:, :, index].view(batch_size, n_heads, 1, 1)

        # 先衰减整份旧状态
        # 广播 (B, H, 1, 1) * (B, H, Dk, Dv) -> (B, H, Dk, Dv)
        S = alpha_t * S
        # kt.shape(B, H, Dk) -> kt.unsqueeze(-2).shape (B, H, 1, Dk)
        # (B, H, 1, Dk) @ (B, H, Dk, Dv) 1 不会广播。变成 (B, H, 1, Dv) 就是 (1, Dk) @ (Dk, Dv) -> (1, Dv)
        # (kt.unsqueeze(-2) @ S).squeeze(-2)  (B, H, 1, Dv) -> (B, H, Dv)
        # p = k_t @ S_old 所以 predicted_v.shape(B, H, Dv)
        predicted_v = (kt.unsqueeze(-2) @ S).squeeze(-2)
        # vt.shape (B, H, Dv) - predicted_v(B, H, Dv)
        # error.shape(B, H, Dv)
        # error = v - p
        error = vt - predicted_v

        # S = S_old + beta * kt @ error
        # beta_t (B, H, 1, 1)
        # kt.unsqueeze(-1) (B, H, Dk, 1)
        # error.unsqueeze(-2) (B, H, 1, Dv)
        # S.shape (B, H, Dk, Dv)
        S = (S + beta_t * kt.unsqueeze(-1) * error.unsqueeze(-2))

        # 当前query读取更新后的状态
        # 这里其实就是当前 q 在 state中查找的信息了 类似已经变成 yt = qt @ S
        # qt.unsqueeze(-2) @ S (B, H, 1, Dk) @ (B, H, Dk, Dv) -> (B, H, 1, Dv)
        # (qt.unsqueeze(-2) @ S).squeeze(-2) (B, H, 1, Dv) -> (B, H, Dv)
        yt = (qt.unsqueeze(-2) @ S).squeeze(-2)
        outputs.append(yt)
    # output 就是 q @ S 的值，也就之前attention 中的context_vec 还没有经过out_proj
    # 它和 Attention 的输出角色相似，都是 query 从历史记忆中读取上下文；只是这里读取的不是原始 KV 列表，而是被压缩和更新后的 State。
    # outputs是个列表 里面每个元素的形状是 (B, H, Dv) 因为是对于token的for循环，所以这里按照2这个维度开始堆叠
    # 相当于之前的outputs的size 放在dim = 2这个位置了，(B, H, len(outputs), Dv) len(outputs) == num_tokens
    # 所以 output.shape (B, H, T, Dv) 没毛病，因为原本attention里面 context 的shape是
    # context = context.transpose(1, 2).contiguous().view(
    #             batch_size, num_tokens, self.n_heads * self.v_head_dim
    #         )
    # 所以output 在外部使用的时候，也需要处理一下，类似 output.transpose(1, 2).contiguous().view(B, T, H * Dv)
    # torch.stack 和 torch.stack 我很容易忘记，这次再次记录一下
    # torch.stack：新增一个维度来叠放
    # torch.cat：沿着已经存在的维度拼接
    output = torch.stack(outputs, dim = 2)
    return output, S


class V5GatedDeltaAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = int(cfg["n_heads"])
        self.n_kv_heads = int(cfg["n_kv_heads"])
        self.emb_dim = int(cfg["emb_dim"])
        self.head_dim = int(cfg["head_dim"])

        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads 必须能被 n_kv_heads 整除")

        self.num_queries_per_kv = (
            self.n_heads // self.n_kv_heads
        )
        attention_bias = cfg.get("attention_bias", False)

        self.W_query = nn.Linear(
            self.emb_dim,
            self.n_heads * self.head_dim,
            bias=attention_bias,
        )
        self.W_key = nn.Linear(
            self.emb_dim,
            self.n_kv_heads * self.head_dim,
            bias=attention_bias,
        )
        self.W_value = nn.Linear(
            self.emb_dim,
            self.n_kv_heads * self.head_dim,
            bias=attention_bias,
        )

        self.alpha_proj = nn.Linear(
            self.emb_dim,
            self.n_heads,
            bias=attention_bias,
        )
        self.beta_proj = nn.Linear(
            self.emb_dim,
            self.n_heads,
            bias=attention_bias,
        )

        self.out_proj = nn.Linear(
            self.n_heads * self.head_dim,
            self.emb_dim,
            bias=attention_bias,
        )

    def expand_kv(self, x):
        if self.num_queries_per_kv == 1:
            return x

        batch_size, n_kv_heads, num_tokens, head_dim = x.shape

        return x[:, :, None, :, :].expand(
            batch_size,
            n_kv_heads,
            self.num_queries_per_kv,
            num_tokens,
            head_dim,
        ).reshape(
            batch_size,
            self.n_heads,
            num_tokens,
            head_dim,
        )

    def forward(self, x, past_kv=None, position_offset=None):
        batch_size, num_tokens, _ = x.shape

        queries = self.W_query(x).view(
            batch_size,
            num_tokens,
            self.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        keys = self.W_key(x).view(
            batch_size,
            num_tokens,
            self.n_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        values = self.W_value(x).view(
            batch_size,
            num_tokens,
            self.n_kv_heads,
            self.head_dim,
        ).transpose(1, 2)

        keys = self.expand_kv(keys)
        values = self.expand_kv(values)

        # [B, T, H] → [B, H, T]
        alpha = torch.sigmoid(
            self.alpha_proj(x)
        ).transpose(1, 2)
        beta = torch.sigmoid(
            self.beta_proj(x)
        ).transpose(1, 2)

        output, S = gated_delta_recurrent(
            queries,
            keys,
            values,
            alpha,
            beta,
            past_state=past_kv,
        )

        context = output.transpose(1, 2).contiguous().view(
            batch_size,
            num_tokens,
            self.n_heads * self.head_dim,
        )
        return self.out_proj(context), S

