# Stage 2.5 Day 1 实验记录

> 完成日期：2026-11-12

## 1. 环境

```text
which python：<project>/stage2_5/.venv/bin/python
Python：3.12.3
PyTorch：2.15.0
设备：CPU
MPS 是否可用：当前不可用（is_built=True，is_available=False）
```

粘贴 `day00_env_check.py` 输出：

```text
python: 3.12.3
torch: 2.15.0
device: cpu
matrix result shape: (128, 128)
finite: True
```

## 2. 实现说明

### Causal Mask

我先用 `torch.ones` 创建 `[seq_len, seq_len]` 的 bool 矩阵，再用
`torch.tril` 只保留主对角线及其下方的 `True`。

Mask 中 `True` 表示当前 Query 允许关注该 Key；`False` 表示该位置被屏蔽。

第 `i` 个 token 在自回归预测中只能读取自己和之前的 token，不能读取未来答案。
因此第 `i` 行只允许第 `0` 到第 `i` 列，形成下三角。

### Scaled Dot-Product Attention

我实际写出的计算顺序：

```text
scores = Q @ K^T
scores = scores / sqrt(d_k)
scores = scores.masked_fill(~mask, -inf)
weights = softmax(scores, dim=-1)
output = weights @ V
```

Softmax 使用最后一维 `dim=-1`，因为最后一维对应所有 Key。
这使每个 Query 对所有 Key 的注意力权重之和为 1。

Mask 需在 softmax 前使用。被禁止的 score 先被置为负无穷，
softmax 后对应权重才会变为 0，未来位置的 Value 便不会进入输出。

## 3. 测试证据

```text
.....                                                                    [100%]
5 passed in 0.90s
```

```text
demo 输出中的 weights shape：(1, 2, 4, 4)
row sums：[[[1., 1., 1., 1.], [1., 1., 1., 1.]]]
first query weights：[1., 0., 0., 0.]
```

## 4. 三个必做实验

### A. 去掉缩放

观察：选择能看到全部 4 个 Key 的最后一个 Query 进行比较。

```text
有缩放：[0.6305, 0.2611, 0.0324, 0.0761]，最大权重 0.630487
无缩放：[0.9214, 0.0761, 0.0002, 0.0023]，最大权重 0.921376
```

解释：去掉 `1/sqrt(d_k)` 后，score 的幅度变大，softmax 输出明显更尖锐：
最大权重更接近 1，其他权重更接近 0。缩放可以控制 score 的数值尺度，
降低 softmax 过早饱和的风险。

### B. 去掉 Causal Mask

观察：

```text
有 mask 时第一个 Query 的权重：[1.0000, 0.0000, 0.0000, 0.0000]
无 mask 时第一个 Query 的权重：[0.1692, 0.4803, 0.2259, 0.1245]
```

解释：去掉 causal mask 后，第一个 Query 对后面三个 Key 的权重不再是 0，
说明它可以读取未来 token。这会在下一 token 预测训练中泄漏答案。

### C. 只改变 Value

weights 是否变化：没有。`weights unchanged: True`，最大差值为 `0.0`。

output 是否变化：有变化。`output unchanged: False`，最大差值为 `10.0`。

解释：权重由 `Q` 和 `K` 通过 `softmax(QK^T/sqrt(d_k))` 决定，其中没有 `V`，
所以只改变 `V` 不会改变权重。但输出等于 `weights @ V`，因此会随 `V` 改变。

## 5. 今日结论

我能从实验支持的结论：

- `QK^T` 生成每个 Query 对所有 Key 的匹配分数。
- softmax 沿 Key 维度计算后，每行权重之和为 1。
- causal mask 能使未来位置的注意力权重变为 0。
- `1/sqrt(d_k)` 缩放能让本次实验中的 softmax 分布更平滑。
- 只改变 `V` 不会改变 weights，但会改变 output。

我不能从实验支持的结论：这只是一组随机小张量实验，不能单凭它证明缩放必然提高任意模型的准确率，
也不能说训练好的注意力一定应该平滑。

仍未解决的问题：当前 Q/K/V 是直接给定的张量，还没有实现从输入 `X` 到 Q/K/V 的可学习线性投影，
也还没有实现 Multi-Head Attention 的拆分、合并和输出投影。这些将在 Day 2 完成。
