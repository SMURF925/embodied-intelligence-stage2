# Stage 2.5 Day 1 课前复习：从“看懂 Attention”到“写出 Attention”

> 先花 25-35 分钟复习，再写 TODO。今天不涉及 Multi-Head、RoPE 或 KV Cache 实现。

## 1. 这份作业对应 Stage 2 哪里

| Stage 2 已学内容 | Stage 2.5 今天要做的事 |
|---|---|
| Day 3：Q/K/V 来源 | 接收已经得到的 Q/K/V 张量 |
| Day 3：`QK^T` 尺寸 | 用矩阵乘法生成 attention scores |
| Day 3：除以 `sqrt(d_k)` | 在代码中正确缩放 scores |
| Day 3：softmax 后乘 V | 返回 weights 和 output |
| Day 4：Causal Mask | 生成下三角 bool mask，并屏蔽未来 |

今天先不实现 `Q=XW_Q` 等线性投影。那部分会在 Day 2 的 Multi-Head Attention 中完成。

## 2. 先回看本地材料

建议只看以下部分，不必重读整阶段：

1. `stage2/daily/Day3_开始学习.md`：第 3 节到第 4 节；
2. `stage2/review/Day3_学习笔记.md`：Attention 矩阵尺寸与公式；
3. `stage2/daily/Day4_开始学习.md`：Causal Mask 部分。

官方扩展资料：

- Stanford CS336：https://cs336.stanford.edu/
- CS336 Assignment 1：https://github.com/stanford-cs336/assignment1-basics
- PyTorch 张量教程：https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
- `torch.matmul`：https://docs.pytorch.org/docs/stable/generated/torch.matmul.html
- `torch.softmax`：https://docs.pytorch.org/docs/stable/generated/torch.softmax.html

阅读官方资料时只回答今天的三个问题，不要陷入整份 Assignment 1：

```text
QK^T 的最后两个维度为何变成 [N_q,N_k]？
softmax 为什么沿 Key 所在的最后一维？
未来位置为什么要在 softmax 前屏蔽？
```

## 3. Q/K/V 重新建立直觉

同一个 token 可以有三种角色：

```text
Q：当前 token 想找什么
K：每个 token 能用什么特征被匹配
V：匹配成功后真正取走的内容
```

这个解释只是角色直觉。Q/K/V 实际是可学习投影得到的数值向量，不是人工写入的自然语言标签。

计算过程：

```text
Q 与所有 K 点积
-> 得到“当前 Query 应该看哪些 Key”的分数
-> softmax 变成权重
-> 用权重对所有 V 加权求和
-> 得到当前 Query 的新表示
```

因此：

- 只改变 V：weights 不应改变，output 会改变；
- 改变 Q 或 K：weights 通常会改变，output 也会随之改变。

## 4. Shape 重新推一遍

省略 batch 和 head，设：

```text
Q: [3,2]
K: [3,2]
V: [3,4]
```

则：

```text
K^T: [2,3]
QK^T: [3,2] @ [2,3] = [3,3]
weights: [3,3]
weights @ V: [3,3] @ [3,4] = [3,4]
```

三个 `[3,3]` 的行分别对应三个 Query；每行的三列对应三个 Key。因此 softmax 沿最后一维，让“一个 Query 对所有 Key 的权重”加起来为 1。

## 5. 为什么缩放

若 Q/K 每个维度的数值尺度相近，维度越多，点积的波动通常越大。过大的分数经过 softmax 后会非常接近 one-hot：最大项接近 1，其余接近 0。

除以 `sqrt(d_k)`。例如 `d_k=8` 时：

```text
sqrt(d_k) = sqrt(8) 约等于 2.828
scaled_score = raw_score / 2.828
```

是为了控制 score 的尺度，让 softmax 不至于过早饱和。今天的必做实验会直接观察这个现象。

## 6. 为什么需要 Causal Mask

训练下一个 token 预测时，完整句子虽然已经在训练数据里，但位置 `i` 不能读取 `i+1` 之后的答案。

四个 token 的允许关系：

```text
T F F F
T T F F
T T T F
T T T T
```

mask 应作用在 scores 上、softmax 之前：禁止位置变成极小值，softmax 后权重变成 0。这样这些未来位置的 V 就不会进入当前输出。

## 7. Warm-up 操作

激活环境并运行：

```bash
cd /path/to/具身智能
source stage2_5/.venv/bin/activate
python stage2_5/labs/day01_warmup.py
```

运行后回答：

1. `scores` 为什么是 `[3,3]`？
2. 每一行 `weights` 的和是多少？
3. 第一行最大的权重对应哪个 Key？
4. 输出为什么仍有 3 行？

## 8. 然后只做第一小题

打开 `stage2_5/labs/day01_attention.py`，只实现：

```python
make_causal_mask(...)
```

先不要写第二个函数。运行：

```bash
pytest -q stage2_5/tests/test_day01_attention.py -k causal_mask_values
```

看到 `1 passed` 后，把实现和输出交给我检查，再进入完整 Attention。
