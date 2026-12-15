# Day 2：CS336 Transformer 总览

> 今日目标：先把 Transformer block 看成一个“信息混合器”，不要急着背完整公式。今天只需要搞清楚 token 进来以后，attention、MLP、residual、layer norm 各自做什么。

## 1. 今天要回答的问题

```text
Transformer block 的输入输出是什么？
Attention、MLP、residual、layer norm 分别解决什么问题？
为什么 Transformer 适合成为 VLA / WAM 的 backbone？
```

## 2. 今日资料

主资料：

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336
- 中文导读：https://zhuanlan.zhihu.com/p/1920481840084550142

建议今天只看：

- CS336 Lecture 1 相关材料。
- 如果视频太长，只看 Transformer / language modeling / training loop 相关部分。

## 3. 2 小时安排

### 0-20 分钟：先画 Transformer 的输入输出

你要先记住：

```text
Transformer 不直接处理文字、图片或动作。
它处理的是 token embedding。
```

对语言模型：

```text
文本 -> tokenizer -> token id -> embedding -> Transformer -> next-token logits
```

对 VLA / WAM：

```text
图像 / 视频 / 语言 / 动作
  -> 各自变成 token 或 embedding
  -> Transformer 融合信息
  -> 输出动作、未来状态、value 或其他预测结果
```

任务：

- 画出“文本进入 Transformer”的流程。
- 再画出“VLA/WAM 多模态输入进入 Transformer”的流程。

### 20-45 分钟：理解 attention

先用直觉：

```text
Attention 的作用是：让每个 token 根据当前任务，从其他 token 那里拿信息。
```

例子：

```text
机器人看到：红色方块、蓝色杯子、桌子边缘
语言指令：拿起红色方块

attention 要让“拿起”更关注“红色方块”，而不是“蓝色杯子”。
```

今天只需要记这个公式的含义：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

逐步解释：

1. 每个 token 先变成 Q、K、V 三种向量。
2. Q 像“我现在想找什么信息”。
3. K 像“我这里有什么信息可被匹配”。
4. V 像“如果你关注我，我真正提供给你的内容”。
5. `QK^T` 是匹配打分。
6. `softmax` 把打分变成权重。
7. 最后乘 `V`，就是按权重汇总信息。

任务：

- 用自己的话解释 Q、K、V。
- 举一个 VLA 例子：哪个 token 应该关注哪个 token？

### 45-65 分钟：理解 MLP

直觉：

```text
Attention 负责 token 之间交换信息；
MLP 负责每个 token 内部加工信息。
```

类比：

```text
attention：开会，大家互相听。
MLP：每个人回到自己脑子里消化刚才听到的信息。
```

任务：

- 写一句话解释：为什么有了 attention 还需要 MLP？

### 65-85 分钟：理解 residual connection

Residual 的形式：

```text
x <- x + F(x)
```

逐步解释：

1. `x` 是原来的表示。
2. `F(x)` 是 attention 或 MLP 产生的新信息。
3. `x + F(x)` 表示保留旧信息，同时加入新信息。
4. 这样深层网络更容易训练，因为模型不必每一层都彻底重写表示。

直觉：

```text
Residual 让模型每一层做“增量修改”，而不是从零重建。
```

任务：

- 用自己的话解释：为什么 residual 能让深层 Transformer 更好训练？

### 85-100 分钟：理解 layer norm

直觉：

```text
Layer norm 的作用是稳定每一层输入的数值范围，让训练更稳。
```

公式直觉：

```text
norm(x) = (x - mean(x)) / sqrt(var(x) + eps)
```

逐步解释：

1. `mean(x)`：算当前表示的平均值。
2. `x - mean(x)`：把整体中心移到 0 附近。
3. `var(x)`：算数值分散程度。
4. `/ sqrt(var(x) + eps)`：把尺度拉到比较稳定的范围。
5. `eps`：防止除以 0。

任务：

- 解释：layer norm 为什么不是“提升能力”的模块，而是“稳定训练”的模块？

### 100-115 分钟：把四个模块串起来

一个常见 Transformer block 可以写成：

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

逐步解释：

1. 先对 `x` 做 layer norm，让输入更稳定。
2. attention 让 token 之间交换信息。
3. residual 把 attention 的新信息加回原表示。
4. 再做一次 layer norm。
5. MLP 对每个 token 内部加工。
6. residual 把 MLP 的新信息加回原表示。

任务：

- 画一个 Transformer block 图。
- 每个箭头旁边写一句“这一步在干什么”。

### 115-120 分钟：今日收束

写 5 句话：

```text
1. Transformer 的输入不是原始文字/图片，而是：
2. Attention 的作用是：
3. MLP 的作用是：
4. Residual 的作用是：
5. Layer norm 的作用是：
```

## 4. 今日输出物

你今天完成后，把下面内容填在这个文件里：

### 4.1 Transformer block 图

可以用文字画：

```text
x
 -> LayerNorm
 -> Attention
 -> + residual
 -> LayerNorm
 -> MLP
 -> + residual
 -> output
```

你的版本：

```text

```

### 4.2 四个模块解释

| 模块 | 我的理解 | 它解决的问题 | 和 VLA/WAM 的关系 |
|---|---|---|---|
| Attention |  |  |  |
| MLP |  |  |  |
| Residual |  |  |  |
| LayerNorm |  |  |  |

### 4.3 Q/K/V 解释

```text
Q：
K：
V：
```

### 4.4 今日 5 句话

```text
1. Transformer 的输入不是原始文字/图片，而是：
2. Attention 的作用是：
3. MLP 的作用是：
4. Residual 的作用是：
5. Layer norm 的作用是：
```

## 5. 今日自测

不用查资料，回答：

1. 为什么 attention 可以把语言指令和图像区域关联起来？
2. 为什么 attention 之后还需要 MLP？
3. residual connection 如果去掉，深层 Transformer 可能遇到什么问题？
4. layer norm 是为了让模型更聪明，还是让训练更稳定？
5. 为什么 Transformer 能自然扩展到 VLA/WAM？

## 6. Day 2 过关标准

你不需要会手写完整 attention 代码，但至少要能做到：

- 看着 Transformer block 图，能说出每一步作用。
- 用自己的话解释 Q/K/V。
- 知道 attention、MLP、residual、layer norm 的分工。
- 能说出 Transformer 为什么适合多模态 token 融合。

## 7. 明天预告

Day 3 会正式进入 multi-head attention。明天会开始看矩阵尺寸，但我会继续按“先直觉，再公式，再例子”的方式拆。
