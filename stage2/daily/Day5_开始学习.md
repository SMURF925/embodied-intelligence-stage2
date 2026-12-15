# Day 5：RoPE / 位置编码

> 今日目标：理解 Transformer 为什么需要位置信息，以及 RoPE 为什么常用于长上下文模型。今天不要求完整推导，只要抓住“位置信息进入 Q/K，相对位置影响 attention 分数”。

## 1. 今天要回答的问题

```text
为什么纯 attention 没有顺序感？
位置编码解决什么问题？
Absolute position、relative position、RoPE 有什么区别？
RoPE 为什么说是把位置编码进 Q/K 的旋转里？
```

## 2. 今日资料

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

建议今天看 positional encoding / RoPE 相关材料。如果看不完，先完成本文档里的概念和小例子。

## 3. 2 小时安排

### 0-20 分钟：为什么 attention 没有顺序感

纯 attention 看的是 token 之间的相似度：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

如果不给位置信息，模型只知道有哪些 token，不知道它们排在第几个。

例子：

```text
狗 咬 人
人 咬 狗
```

这两句话 token 一样，但顺序不同，含义完全不同。

所以需要位置编码告诉模型：

```text
这个 token 在第几个位置。
两个 token 相隔多远。
```

### 20-45 分钟：三类位置方法

### Absolute Position Embedding

直觉：

```text
给第 1、2、3、... 个位置各自一个位置向量，然后加到 token embedding 上。
```

形式：

```text
x_i = token_embedding_i + position_embedding_i
```

优点：
- 简单。

问题：
- 对训练长度之外的位置泛化较弱。
- 更像记住“绝对编号”，不天然表达两个 token 的相对距离。

### Relative Position Bias

直觉：

```text
attention 打分时，根据两个 token 的相对距离加一个偏置。
```

例子：

```text
相邻 token：加一种 bias
相隔 10 个位置：加另一种 bias
```

它更关注：

```text
两个 token 相隔多远
```

### RoPE

直觉：

```text
RoPE 不直接把位置向量加到 x 上，而是根据位置旋转 Q 和 K。
```

它的关键效果：

```text
两个位置的相对距离，会体现在 Q 和 K 的点积里。
```

### 45-80 分钟：RoPE 的二维旋转直觉

先看二维向量旋转。

一个二维向量：

```text
[x1, x2]
```

旋转角度 `theta` 后：

```text
x1' = x1 * cos(theta) - x2 * sin(theta)
x2' = x1 * sin(theta) + x2 * cos(theta)
```

逐步解释：

1. 原向量是 `[x1, x2]`。
2. `cos(theta)` 和 `sin(theta)` 决定旋转角度。
3. 旋转不只是加一个数，而是改变向量方向。
4. RoPE 会让不同位置对应不同旋转角度。

在 Transformer 中：

```text
位置 i 的 Q 会旋转 i 对应的角度。
位置 j 的 K 会旋转 j 对应的角度。
```

于是：

```text
Q_i 和 K_j 的点积，会自然包含 i 和 j 的相对位置信息。
```

你今天只需要记：

```text
RoPE = 根据位置旋转 Q/K，让 attention 分数感知相对位置。
```

### 80-105 分钟：RoPE 和 VLA / WAM 的关系

语言模型里，位置表示 token 顺序。

视频 / WAM 里，位置可能包括：

- 文本 token 的顺序。
- 图像 patch 的二维空间位置。
- 视频 frame 的时间位置。
- 动作序列的时间位置。
- 历史观测和当前观测的先后关系。

所以位置编码对 WAM 特别重要：

```text
WAM 不只要知道“看到了什么”，还要知道“什么时候看到、在哪里看到、动作前后顺序是什么”。
```

### 105-120 分钟：今日输出

完成下面内容。

## 4. 今日输出物

### 4.1 三类位置编码对比

| 方法 | 直觉 | 位置信息加在哪里 | 优点 | 局限 |
|---|---|---|---|---|
| Absolute position embedding |  |  |  |  |
| Relative position bias |  |  |  |  |
| RoPE |  |  |  |  |

### 4.2 RoPE 一句话

```text
RoPE 的核心直觉是：
```

### 4.3 二维旋转公式解释

```text
x1' = x1 * cos(theta) - x2 * sin(theta)
x2' = x1 * sin(theta) + x2 * cos(theta)
```

我的解释：

1. 
2. 
3. 

### 4.4 和 WAM 的关系

```text
位置编码对 WAM 重要，因为：
```

## 5. 今日自测

1. 为什么纯 attention 不知道 token 顺序？
2. absolute position embedding 是把位置加在哪里？
3. relative position bias 关注绝对编号还是相对距离？
4. RoPE 主要作用在 Q/K 还是 V？
5. 为什么 RoPE 能让 attention 分数包含相对位置信息？
6. 视频模型和 WAM 里，位置除了文本顺序，还包括什么？

## 6. 过关标准

- 能解释为什么 attention 需要位置编码。
- 能区分 absolute、relative、RoPE。
- 能说出 RoPE 是“旋转 Q/K”而不是“给 embedding 加位置向量”。
- 能把位置编码和视频时间、动作顺序联系起来。
