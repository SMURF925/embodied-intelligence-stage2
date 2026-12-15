# Day 3：Multi-Head Attention

> 今日目标：把 attention 从“听起来懂”推进到“能看懂矩阵尺寸”。今天不追求推导复杂代码，重点是 Q/K/V、softmax 权重、多头分工。

## 1. 今天要回答的问题

```text
Q、K、V 分别从哪里来？
Attention(Q,K,V) 公式每一步在做什么？
Multi-head 为什么不是简单重复算很多遍？
```

## 2. 今日资料

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

建议今天看 CS336 中 attention / Transformer architecture 相关部分。视频不用全啃完，先对着今天的任务看。

## 3. 2 小时安排

### 0-20 分钟：复习 Day 2

先默写：

```text
Q：我想找什么信息
K：我有什么信息能被匹配
V：我真正提供的内容
```

然后补一句：

```text
Q、K、V 不是人工写死的，而是由同一个输入 x 经过三组可学习线性层变出来的。
```

公式：

```text
Q = XW_Q
K = XW_K
V = XW_V
```

逐步解释：

1. `X` 是输入 token embeddings。
2. `W_Q`、`W_K`、`W_V` 是模型训练出来的参数矩阵。
3. 同一个 token 表示 `X`，会被投影成三种角色：query、key、value。
4. 所以 attention 不是手写规则，而是训练出来的匹配方式。

### 20-55 分钟：看懂 attention 矩阵尺寸

假设：

```text
batch size = 1
sequence length = 3
hidden dim = 4
head dim = 2
```

输入：

```text
X: [3, 4]
```

投影矩阵：

```text
W_Q: [4, 2]
W_K: [4, 2]
W_V: [4, 2]
```

得到：

```text
Q = XW_Q: [3, 2]
K = XW_K: [3, 2]
V = XW_V: [3, 2]
```

计算注意力分数：

```text
QK^T: [3, 2] x [2, 3] = [3, 3]
```

这个 `[3, 3]` 的含义：

```text
第 i 行第 j 列 = 第 i 个 token 对第 j 个 token 的关注分数
```

任务：

- 自己写一遍上面的尺寸变化。
- 回答：为什么 `QK^T` 的结果是 `[seq_len, seq_len]`？

### 55-80 分钟：拆公式

核心公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

逐步理解：

1. `QK^T`：得到 token 两两之间的匹配分数。
2. `/ sqrt(d_k)`：把分数缩小一点，避免 softmax 太极端。
3. `softmax(...)`：每一行变成一组权重，加起来等于 1。
4. `softmax(...) V`：每个 token 按权重从所有 value 中拿信息。

为什么除以 `sqrt(d_k)`：

```text
d_k 越大，Q 和 K 的点积数值通常越大。
点积过大时，softmax 会接近 one-hot。
softmax 太尖，模型早期训练会不稳定。
除以 sqrt(d_k) 是为了控制分数尺度。
```

任务：

- 用一句话解释 `softmax(QK^T)` 得到的是什么。
- 用一句话解释为什么最后要乘 `V`。

### 80-105 分钟：理解 multi-head

单头 attention：

```text
所有信息都通过一套 Q/K/V 看关系。
```

多头 attention：

```text
把 hidden dim 分成多个 head，每个 head 有自己的 Q/K/V 投影，从不同子空间看关系。
```

直觉例子：

```text
指令：把蓝色杯子放到红色方块左边。
```

不同 head 可能关注：

- head 1：颜色匹配，蓝色对应杯子，红色对应方块。
- head 2：物体类别，杯子是操作对象，方块是参照物。
- head 3：空间关系，左边、旁边、上方。
- head 4：动作关系，把、放到、抓取、移动。

所以 multi-head 不是“重复算很多遍”，而是让模型并行学习多种关系。

### 105-120 分钟：今日输出

完成下面内容：

## 4. 今日输出物

### 4.1 矩阵尺寸默写

```text
X:
W_Q:
W_K:
W_V:
Q:
K:
V:
QK^T:
attention weights:
output:
```

### 4.2 公式逐步解释

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

我的解释：

1. 
2. 
3. 
4. 

### 4.3 Multi-head 解释

```text
Multi-head attention 不是简单重复计算，而是：
```

### 4.4 VLA / WAM 例子

写一个例子：

```text
输入：
哪些 token 应该互相关注：
为什么：
```

## 5. 今日自测

1. Q、K、V 是人工定义的语义，还是线性层学出来的表示？
2. `QK^T` 的矩阵大小为什么是 `[seq_len, seq_len]`？
3. softmax 后每一行代表什么？
4. 为什么 attention 最后要乘 V？
5. multi-head attention 的优势是什么？

## 6. 过关标准

- 能解释 Q/K/V 的来源。
- 能说清 `QK^T -> softmax -> 加权 V` 的流程。
- 能写出一个 3-token attention 的矩阵尺寸例子。
- 能说出 multi-head 和 VLA/WAM 多关系建模的联系。
