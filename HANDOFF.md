# 交接文档：S1-C MTP（截至 2026-12-09）

> 给 Kimi：本文按 AGENTS.md 的交接要求写，只记录真实发生过的事。**未运行的代码不写成通过。**
> 本文件是助手新建的仓库根文件，位置不合适可以直接移动或删除。

## 0. 一句话现状

MTP 第一层（训练语义）与第二层（推理语义）已验收；第三层（系统收益）只跑通一次 3 轮样本的接受率，没有计时。`v5_forge/` 与 `tests/` 已按概念整理成一级子包，全量 `282 passed`，但**整理后的 tests 和三个新文件都还没提交**。

## 1. 先读 AGENTS.md（协作约束）

- 学习模式：代码、测试、训练、benchmark 由用户亲自写入和运行；助手负责讲解、给最小代码与测试建议、审查、排障、验收。
- 未经用户当场明确授权：不改项目文件、不代跑测试 / 训练 / benchmark。
- 不主动 commit / push。
- 版本间代码故意不复用：MTP 只用 V5 内部零件，不 import `v3_modern` / `v4` / `squid.generate.speculative`；`squid.generate.engine`（版本无关工具）可用。
- 未运行的代码不得写成"已通过"；笔记里的数字必须与真实执行结果一致。
- 用户的理解偏好：卡住时退回标量、下标、单 Token、多层 for 循环；明确说过"现在是单线程，不要往矩阵扯"。答疑时他要"他讲我判"（对 / 有偏差 / 缺一点）。

## 2. 实际写入的代码（用户手敲）

| 文件 | 内容 |
| --- | --- |
| `src/squid/model/v5_forge/mtp/mtp.py` | `V5MTPModule`：`enorm` / `hnorm` / `eh_proj = nn.Linear(2D, D, bias=False)` / 一个 `V5TransformerBlock`（dense FFN + GQA）。共享 `tok_emb` / `final_norm` / `out_head` 通过 forward 参数传入，不注册成子模块 |
| `src/squid/model/v5_forge/gpt.py` | 新增 `forward_features`（返回 `final_norm` 之前的 hidden）、`mtp_logits`（切 `hidden[:, :-2]` / `input_ids[:, 1:-1]`，`T<3` 抛 ValueError）、`forward_train`；`forward` 复用 `forward_features`，返回契约一字未改 |
| `src/squid/model/v5_forge/mtp/mtp_decode.py` | `truncate_cache(past_kv, length)`（沿 dim=2 截断）与 `generate_with_mtp(model, idx, max_new_tokens, return_stats=False)` |
| `tests/mtp/test_v5_mtp.py` | 15 个测试（13 训练语义 + 投机基线 + 强制接受） |
| `scripts/v5_mtp_smoke_checkpoint.py` | 50 步 smoke 训练并 `save_checkpoint` |
| `scripts/v5_mtp_acceptance_probe.py` | 加载 checkpoint，量一次接受率 |
| `data/model_pth/v5_forge/mtp_smoke.pt` | 330 KB，被 `.gitignore` 的 `/data/` 忽略（`git check-ignore` 已确认） |

## 3. 目录整理（助手执行，用户单次授权）

`v5_forge` 拆成三个子包，文件名一律不改：

```text
attention/  attention.py  mla.py  mla_attention.py
moe/        moe.py  moe_sparse.py  moe_metrics.py
mtp/        mtp.py
block.py  rope.py  moe_params.py  gpt.py   ← 留根
```

新增 3 个只含 docstring 的 `__init__.py`，更新 9 处内部 import 与 13 处测试 import；`scripts/v5_generation_benchmark.py` 无需改动。

`tests` 则是 83 个根目录测试文件移进 17 个概念子包：

```text
attention  moe  mtp  rope  model  quantization  tokenizer  data
generate   benchmark  eval  train  checkpoints  weight_edit
cases      edit  env
```

`test_qwen/`、`test_qwen3/` 保留为模型家族目录，只去掉 `test_` 前缀。每个子包都有空 `__init__.py`，一共 20 个。

路径修正：

- 33 个从根目录下沉的文件里，`Path(__file__).resolve().parents[1]` 改成 `parents[2]`（共 37 处）。这些测试在模块顶层用 `runpy.run_path` 加载 `scripts/*.py`，下沉一层后仓库根就变了。
- `tests/train/test_pretrain_model.py` 的 `Path(__file__).resolve().parent` 改成 `.parents[1]`；`tests/test_content_file/` 留在 `tests/` 不动。

## 4. 运行过的命令与真实输出

```text
uv run pytest -q tests
282 passed in 529.24s (0:08:49)

uv run pytest --collect-only -q tests
282 tests collected in 2.77s

uv run pytest -q tests/mtp/test_v5_mtp.py
15 passed in 8.04s

uv run pytest -q tests/test_v5_mtp.py::test_mtp_speculative_matches_greedy_baseline -s
stats: {'rounds': 8, 'accepted': 0, 'rejected': 8}
1 passed in 0.66s
（注：这一条是在 tests 整理之前用旧路径跑的）

13 文件 V5 子集，整理后的等价路径：
uv run pytest -q tests/attention tests/moe tests/mtp tests/rope tests/model tests/train tests/benchmark
57 passed in 8.34s

uv run python scripts/v5_mtp_smoke_checkpoint.py
step=10 task=11.624491 mtp=3.098601 aux=1.057558 total=11.944926
step=20 task=6.856529  mtp=1.150211  aux=1.064605 total=6.982196
step=30 task=3.269764  mtp=0.372663  aux=1.054977 total=3.317580
step=40 task=1.309995  mtp=0.093188  aux=1.024109 total=1.329555
step=50 task=0.163816  mtp=0.043047  aux=1.009169 total=0.178213
saved: data/model_pth/v5_forge/mtp_smoke.pt

uv run python scripts/v5_mtp_acceptance_probe.py
meta: {'created_at': '2026-12-08T22:34:13', 'steps': 50,
       'data': 'single sequence [[1, 2, 3, 4, 5, 6, 7, 8]]',
       'task_loss': 0.16381625831127167, 'mtp_loss': 0.04304652288556099}
has_optimizer: True
mtp_enabled: True n_layers: 2
baseline: [[1, 2, 3, 4, 5, 6, 7, 8]]
mtp     : [[1, 2, 3, 4, 5, 6, 7, 8]]
stats   : {'rounds': 3, 'accepted': 2, 'rejected': 1}
acceptance_rate=0.667 tokens_per_round=1.667
```

## 5. 已验证

第一层（训练语义）：

1. 关闭时零新增参数、无 `mtp.` 键、logits 与原模型一致；
2. 启用时新增键全部在 `mtp.*`，同 seed 下主干参数逐位相同；
3. 标签偏移：切片长度均为 T-2、因果不变量成立、训练可收敛（没有手算标签断言）；
4. `T<3` 抛错、`T=3` 单行、尾部不参与；
5. 因果边界：改 `ids[k]`，行 `t ≤ k-2` 不变，行 `t ≥ k-1` 允许变；
6. `mtp_loss` 单独 backward 时梯度到达 MTP 全部参数、主干第 0 层全部参数、`tok_emb.weight`，全部有限；
7. 50 步 smoke：task 与 mtp 两条损失都下降、aux 稳定、全部有限；
8. checkpoint 往返一致，`config["mtp_enabled"]` 随存，两个方向的不匹配都被 `strict=True` 拒绝；
9. 整理后 V5 子集 `57 passed`。

第二层（推理语义）：

- 位置规则三条：增量调用与全序列逐位一致；RoPE 整体平移不改变 MTP 输出；`position_offset=1` 与 `2` 结果不同（不能用独立连续计数）；
- 拒绝路径：8 轮全拒绝，输出与贪心基线逐 token 一致；
- 接受路径：`OracleDraft` 桩强制 `rounds=4 / accepted=4 / rejected=0`，输出仍与贪心基线一致，含末尾 `idx[:, :prompt_len + max_new_tokens]` 截断；
- 真实权重上：`baseline == mtp == [[1, 2, 3, 4, 5, 6, 7, 8]]`。

目录整理：

- `--collect-only` 报 `282 tests collected` 且无 import 错误 —— 模块顶层的 `runpy.run_path` 在导入阶段就执行过，路径修正已真实生效；
- 全量 `282 passed`（这是第一次全量跑，没有整理前的全量基线可比）。

## 6. 仍未验证

- 加了"强制接受"测试之后，全量回归没有重跑（按收集数应为 283）；`282 passed` 那次早于它。
- `generate_with_mtp` 的两个守卫没有测试：`model.mtp is None` → `RuntimeError`；`idx.shape[0] != 1` → `ValueError`。
- MLA + MTP decode 没跑过。`truncate_cache` 的 `[:, :, :length]` 对 MLA 的 `(B, 1, T, dim)` 布局在结构上对得上，但没有测试。
- 接受路径用的是桩；真实 MTP 模块的自身 cache 在"接受后继续"的场景下，只有拒绝路径给的间接证据。
- 拒绝发生在哪一轮、错成什么：`stats` 只计数，没有记录每轮的 `a / b / a'`。
- 第三层：接受率只有 1 条 prompt、3 轮、5 个 token；没有计时；不预设任何提速。
- 训练侧那次默认 28 层配置的 50 步 smoke，具体 loss 数字在会话记录里溯源不到，所以本文只写结论、不写数值。

## 7. 已知坑（别重踩）

- `self.mtp` 是注册过的子模块，用普通类覆盖会抛 `TypeError: cannot assign ... as child module` → 桩必须继承 `nn.Module`；桩里存 model 引用要用 dict，否则会把 model 注册成子模块而成环。
- `out_head` 与 `tok_emb.weight` 绑定（`gpt.py:81`）→ 不能靠"把 `out_head` 改成常数头"来制造 100% 接受，会把 embedding 一起毁掉。
- `store.load_model`（`store.py:32`）硬编码 v1 `GPTModel` → V5 必须 `load_checkpoint` + `GPTModelV5(checkpoint["config"])`。
- `save_checkpoint` 不建目录 → 先 `path.parent.mkdir(parents=True, exist_ok=True)`。
- `tests/` 下沉一层后，`parents[1]` 必须改成 `parents[2]`。
- `tests/mtp/test_v5_mtp.py` 的 `make_cfg` 没有设 `n_layers`，落到默认 28 层。
- 验证前向 `query_len=2` 会切 mask 缓冲区，测试里必须 `context_length=16`（默认 8 会被撑破）。
- MTP 模块只有一个 block，cache 长度断言要写 `past_kv[0].shape[2]`，不是主模型 per-layer 的 `past_kv[0][0].shape[2]`。

## 8. 待用户决策

- `tests/qwen`、`tests/qwen3` 是否按概念拆开（`qwen3` 里还有 `test_attention_v4_*`、`test_rope_v4`、`test_rmsnorm_v4`、`test_swiglu_v4`）。
- 几个归类是助手的判断，可直接 `mv`：`weight_edit/`（与 i6 代码编辑无关，所以没有合并）、`cases/` 与 `edit/` 的切分、`test_hugging_face_model.py` → `qwen/`、`test_compare_base_sft.py` → `eval/`。
- git：MTP 源码已在 `dc45d43`（12-08 21:57「新增mtp代码」）提交。tests 整理（100 个未暂存删除 + 19 个未跟踪目录）、`mtp_decode.py` 与两个脚本（状态 `AM`：已 add 进索引，但工作区还有后续改动）都还没提交，提交前需要用户自己 `git add -A`。

## 9. 用户的当前理解（重要，别推翻）

用户昨天自己讲通了 MTP 训练侧的本质：

```text
h_10 + t_11（训练时是标准答案）→ MTP 模拟 h_11 → 预测 t_12
```

他明确说**推理侧还没有理解**（回滚与 cache 后面再继续）；"推理时 `t_11` 由主 head 提供"是他自己顺着这条线推出来的。

两个 norm 的理由他也想通了：`enorm` / `hnorm` 把两个来源不同、尺度不同的向量拉到同一量级，再让 `eh_proj` 学怎么混合；只用一个 norm 或不 norm，MTP 头会退化成主模型的一个额外层。

他还有一个更大的感悟：同一个 LLM 在训练侧和推理侧可以认为是两个物种，权重是它们之间唯一的连接点，代码不是。

博客笔记已记录：`/Users/lv/lv_repo/lv_blog/content/llm/手搓LLM笔记35-V5-Forge-MTP.md`（381 行，未提交）。其中第四节里"训练侧 `t_11` 是标准答案 / 推理侧 `t_11` 是主 head 出的权威 token"这两行对照是助手排的，用户还没确认过。

## 10. 下一步唯一建议

先陪用户把推理侧按他自己那条主线想通（`t_11` 由主 head 提供 → MTP 出草稿 → 主模型验证 → 接受 / 拒绝 → cache 截断与回滚），再扩大接受率样本（多条前缀 prompt 累加 rounds / accepted，再加一条分布外 prompt 看接受率是否塌掉）。TTFT / Decode TPS / 显存 / Goodput 的口径设计排在这两步之后，不预设提速。
