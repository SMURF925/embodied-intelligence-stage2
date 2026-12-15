# Day 3：Multi-Head Attention 学习笔记

> 学习日期：2026-09-10  
> 主题：Q/K/V 的来源、Attention 矩阵尺寸、softmax 权重与多头分工

## 1. 今天的目标

- 理解 Q、K、V 是如何从输入 `X` 得到的。
- 能跟踪 `QK^T → softmax → 加权 V` 的矩阵尺寸和含义。
- 理解 Multi-Head Attention 为什么不等于简单重复计算。
- 能把多头分工联系到 VLA / WAM 的多关系建模。

## 2. Q、K、V 从哪里来

```text
Q = XW_Q
K = XW_K
V = XW_V
```

- `X` 是输入 token embeddings 组成的矩阵。
- `W_Q`、`W_K`、`W_V` 是三组不同的可学习参数矩阵。
- 三组参数在训练中通过梯度下降学习，不是人工写好的语义规则。
- 同一个 token 被投影成三种表示，分别承担查询、接受匹配和提供内容的角色。

直觉记忆：

```text
Q：我想寻找什么信息。
K：我有什么信息能与你匹配。
V：匹配后我能提供什么实际内容。
```

需要特别修正：Q/K/V 不能只说“从 Transformer 架构中来”。准确因果链是：

```text
输入 embeddings X
→ 分别乘可学习矩阵 W_Q、W_K、W_V
→ 得到 Q、K、V
→ 参数通过训练逐渐学会有效的匹配和内容表示
```

## 3. Attention 的矩阵尺寸

假设：

```text
seq_len = 4
hidden_dim = 6
head_dim = 3
```

则：

```text
X:   [4, 6]
W_Q: [6, 3]
W_K: [6, 3]
W_V: [6, 3]

Q = XW_Q: [4, 3]
K = XW_K: [4, 3]
V = XW_V: [4, 3]

K^T:       [3, 4]
QK^T:      [4, 4]
```

`QK^T` 的第 `i` 行第 `j` 列表示：第 `i` 个查询 token 的 Q 与第 `j` 个 token 的 K 的点积，即 token `i` 对 token `j` 的原始匹配分数。

结果是 `[seq_len, seq_len]`，因为序列中的每个 token 都要与序列中的每个 token 计算一次匹配分数。

## 4. Attention 公式

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

逐步解释：

1. `QK^T`：计算所有 token 两两之间的匹配分数。
2. `/ sqrt(d_k)`：控制点积分数的尺度，避免 softmax 过早变得极端。
3. `softmax(...)`：对每一行分别归一化，得到注意力权重；每行总和为 1。
4. `weights × V`：每个查询 token 按自己的权重，对所有 token 的 V 加权求和。

Q 和 K 决定“关注谁、关注多少”，V 提供最终被汇总的实际内容。

若：

```text
attention weights: [6, 6]
V:                 [6, 3]
```

则：

```text
output: [6, 3]
```

输出第 `i` 行表示第 `i` 个查询 token 从全部六个 V 汇总得到的新表示。

## 5. Multi-Head Attention

典型情况下：

```text
d_head = d_model / num_heads
```

若：

```text
X:         [7, 12]
num_heads: 3
d_head:    4
```

则每个 head 的输出为：

```text
head_1: [7, 4]
head_2: [7, 4]
head_3: [7, 4]
```

拼接后：

```text
Concat(head_1, head_2, head_3): [7, 12]
```

随后通常再经过输出投影 `W_O`，组合不同 head 提取的信息。

Multi-head 不是把完全相同的 Attention 重复多遍。每个 head 有自己的投影表示，可以从不同子空间学习不同关系。多个 head 的具体分工由训练形成，并非人工指定。

## 6. VLA / WAM 例子

输入：

```text
机械臂避开杯子，把方块推到桌子中央。
```

不同 head 可能关注：

- 空间关系：杯子、方块与桌子中央的相对位置，用于避障和路径规划。
- 动作后果：推动方向和力度如何影响方块未来的运动，体现 WAM 的动作条件世界变化。
- 物体角色或视觉特征：杯子是障碍物、方块是操作对象、桌子中央是目标区域。

这些只是用于理解的可能分工，不代表某个固定编号的 head 必然拥有确定的人类语义。

## 7. 今日自测修正版

1. Q、K、V 来自输入 `X` 的三组可学习线性投影：`Q=XW_Q`、`K=XW_K`、`V=XW_V`。它们的参数由训练得到，Q/K/V 的自然语言解释只是角色直觉，不是人工固定规则。
2. 当 `X:[4,6]`，`W_Q、W_K、W_V:[6,3]` 时，`Q、K、V:[4,3]`，`QK^T:[4,4]`。
3. softmax 后第 `i` 行表示第 `i` 个 token 对全部 token 的注意力权重分布，这一行的总和为 1。
4. Attention 最后乘 V，是为了按照已经算出的注意力权重，对各 token 真正提供的内容进行加权汇总。
5. Multi-head 的优势是使用不同投影子空间，从多个角度并行学习 token 之间的不同关系，再将结果合并。

## 8. 今日 5 句话

1. Q、K、V 是输入 `X` 分别经过三组可学习线性投影得到的，不是人工写死的语义规则。
2. `QK^T` 产生 `[seq_len, seq_len]` 的矩阵，其中每个元素表示一个查询 token 对一个 key token 的匹配分数。
3. softmax 对注意力矩阵逐行归一化，每一行表示一个查询 token 对所有 token 的注意力分布，权重总和为 1。
4. Q 和 K 决定关注谁与关注多少，V 提供按权重汇总的实际内容。
5. Multi-head Attention 通过不同投影子空间并行学习空间、物体、动作和时间等关系，因此适合 VLA / WAM 的多模态建模。

## 9. 需要复习的薄弱点

### 9.1 Q/K/V 的精确来源

当前最主要的薄弱点是回答“Q/K/V 从哪里来”时只说“从 Transformer 架构中来”。需要能够脱口而出：

```text
Q = XW_Q
K = XW_K
V = XW_V
```

其中 `X` 是输入 embeddings，三个 `W` 是通过训练学到的参数矩阵。

### 9.2 “每行输出”的主语

需要继续区分：

```text
注意力矩阵第 i 行：token i 对所有 token 的关注权重。
Attention 输出第 i 行：token i 从所有 V 汇总得到的新表示。
```

不要把“token i 收集别人信息”与“token i 被别人关注”混在一起。

### 9.3 多头分工不是人工指定

可以用颜色、空间、动作等关系解释多头直觉，但要记住每个 head 的真实分工由数据和训练形成，不一定具有清晰、固定的人类语义。

## 10. 过关判断

Day 3 基本过关。矩阵乘法尺寸、`QK^T` 元素含义、softmax 逐行权重、乘 V 的原因和 multi-head 尺寸都已掌握。下一步首先复习 Q/K/V 的精确生成公式，再进入后续内容。
