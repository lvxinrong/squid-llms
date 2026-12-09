"""
V5-C2 最小 MTP 投机解码（单层 MTP、GQA、贪心、batch=1）。

教学级最小实现：每轮一次草稿 + 一次验证。
不做多深度、不做采样、不做生产级优化。
"""

import torch


def truncate_cache(past_kv, length):
    """沿 token 轴（dim=2）截断 GQA 主 cache。"""
    return [
        (keys[:, :, :length], values[:, :, :length])
        for keys, values in past_kv
    ]


def generate_with_mtp(model, idx, max_new_tokens, return_stats=False, return_trace=False, on_token=None,):
    """用单层 MTP 做投机解码，输出必须与同配置贪心基线一致。

    每轮：
        1. 主 head 在 h_last 上出权威 token a（不是草稿）
        2. MTP 用 (h_last, a) 出草稿 b
        3. 主模型一次前向吃 [a, b]，在 a 的位置出权威预测 a'
        4. a' == b 则接受 a、b；否则只接受 a，主 cache 截回一位
    """
    if model.mtp is None:
        raise RuntimeError("MTP 未启用：cfg['mtp_enabled'] 必须为 True")
    if idx.shape[0] != 1:
        raise ValueError("只支持 batch_size=1")

    prompt_len = idx.shape[1]
    mtp = model.mtp
    stats = {"rounds": 0, "accepted": 0, "rejected": 0}
    trace = []

    with torch.no_grad():
        # prefill：拿到主 cache 和最后一个已提交位置的 hidden
        hidden, past_kv, _ = model.forward_features(idx)
        h_last = hidden[:, -1:]
        mtp_past_kv = None

        while idx.shape[1] - prompt_len < max_new_tokens:
            # 1) 主 head → 权威 token a
            logits = model.out_head(model.final_norm(h_last))
            a = logits[:, -1, :].argmax(dim=-1, keepdim=True)

            # 2) MTP → 草稿 b
            #    RoPE 位置 = h_last 的主序列位置，与训练一致
            mtp_logits, mtp_past_kv = mtp(
                h_last,
                a,
                model.tok_emb,
                model.final_norm,
                model.out_head,
                past_kv=mtp_past_kv,
                position_offset=idx.shape[1] - 1,
            )
            b = mtp_logits[:, -1, :].argmax(dim=-1, keepdim=True)

            # 3) 主模型一次前向验证 [a, b]
            verify_input = torch.cat([a, b], dim=1)
            verify_hidden, verify_cache, _ = model.forward_features(
                verify_input,
                past_kv=past_kv,
                position_offset=idx.shape[1],
            )
            verify_logits = model.out_head(model.final_norm(verify_hidden))
            a_prime = verify_logits[:, 0, :].argmax(dim=-1, keepdim=True)
            accepted = torch.equal(a_prime, b)
            trace.append({
                "round": stats["rounds"],
                "a": int(a.item()),
                "b": int(b.item()),
                "c": int(a_prime.item()),
                "accepted": accepted,
            })

            if accepted:
                idx = torch.cat([idx, a, b], dim=1)
                past_kv = verify_cache
                h_last = verify_hidden[:, -1:]

                if on_token is not None:
                    on_token(int(a.item()))
                    on_token(int(b.item()))

                stats["accepted"] += 1
            else:
                idx = torch.cat([idx, a], dim=1)
                past_kv = truncate_cache(verify_cache, idx.shape[1])
                h_last = verify_hidden[:, 0:1]

                if on_token is not None:
                    on_token(int(a.item()))

                stats["rejected"] += 1

            stats["rounds"] += 1

    # 接受时一轮可能多出 1 个，截到恰好 max_new_tokens
    idx = idx[:, :prompt_len + max_new_tokens]

    if return_trace:
        return idx, stats, trace
    if return_stats:
        return idx, stats
    return idx