# Stage 2.5 Day 2 课前复习：从单头 Attention 到多头 Attention

> 先用 25-35 分钟完成 warm-up，再写 Multi-Head Attention 的 TODO。

## 1. 今天和 Day 1 的关系

Day 1 中，Q/K/V 已经是形状为 `[B,H,N,D_h]` 的张量。今天需要补上前后两端：

```text
输入 X: [B,N,D]
-> 线性投影得到 Q/K/V: [B,N,D]
-> 拆成多头: [B,H,N,D_h]
-> 调用 Day 1 Attention
-> 合并多头: [B,N,D]
-> 输出投影: [B,N,D]
```

三个维度的关系：

```text
D = H * D_h

例如：
D = 12
H = 3
D_h = 12 / 3 = 4
```

- `D`：模型总维度 `d_model`；
- `H`：头数 `num_heads`；
- `D_h`：每个头的维度 `head_dim`。

## 2. Q/K/V 不再是手工给定

输入 `X` 的形状是 `[B,N,D]`：

```text
B = batch size
N = token 数量
D = 每个 token 的特征维度
```

三个可学习投影为：

```text
Q = X @ W_Q + b_Q
K = X @ W_K + b_K
V = X @ W_V + b_V
```

当 `W_Q/W_K/W_V` 的形状都是 `[D,D]` 时，Q/K/V 的形状仍是 `[B,N,D]`。
“可学习”的意思是：训练时梯度会更新这些矩阵，模型自己学会用什么特征做匹配和传递内容。

## 3. 拆头的两步

例如：

```text
B = 2
N = 5
D = 12
H = 3
D_h = D / H = 4
```

第一步，把最后的 `D=12` 拆成 `H=3` 和 `D_h=4`：

```text
[2,5,12] -> reshape -> [2,5,3,4]
```

第二步，把 head 维换到 sequence 维前面：

```text
[2,5,3,4] -> transpose(1,2) -> [2,3,5,4]
```

这样 Day 1 的矩阵乘法会把 `B` 和 `H` 当作批次维，对每个 head 分别计算：

```text
Q:   [B,H,N,D_h]
K^T: [B,H,D_h,N]
QK^T:[B,H,N,N]
```

## 4. 合并头要走反向路线

```text
[B,H,N,D_h]
-> transpose(1,2)
-> [B,N,H,D_h]
-> reshape
-> [B,N,D]
```

不能直接把 `[B,H,N,D_h]` reshape 成 `[B,N,D]`，因为那样会把 head 和 token 的顺序混在一起。

## 5. 为什么需要多头

多头不是把同一份 Attention 简单复制多次。Q/K/V 的投影参数会训练，
不同 head 可以在不同子空间中学习不同的匹配关系。

需要注意：“某个头一定学语法，另一个一定学指代”只是可能的解释，
不是由结构本身保证的结论。

## 6. Mask 如何同时给多个头使用

Causal mask 的形状可以只是 `[N,N]`，Attention scores 是 `[B,H,N,N]`。
PyTorch 广播时，同一个 mask 会应用到所有 batch 和 head：

```text
mask:   [      N,N]
scores: [B,H,  N,N]
```

因此每个 head 的未来位置都会被屏蔽，但允许位置上的具体权重可以不同。

## 7. Warm-up

运行：

```bash
python stage2_5/labs/day02_warmup.py
```

回答：

1. 从 `[1,3,8]` 拆成 2 个 head 后，形状是什么？
2. token 0 在 head 0 和 head 1 中分别是哪些数？
3. 为什么 reshape 后还要 transpose？
4. split 再 merge 后是否应与原张量完全相等？为什么？

回答完先发给我检查，然后再写 `split_heads` 和 `merge_heads`。
