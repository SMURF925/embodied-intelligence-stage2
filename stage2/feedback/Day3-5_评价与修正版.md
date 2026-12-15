# Day 3-5 评价与修正版

## 1. 总体评价

完成度：良好，可以进入 Day 6。

这三天你的理解质量明显上来了，尤其是：

- Day 3 已经能把 `QK^T` 的矩阵尺寸、逐行 softmax、乘 `V` 的意义说清楚。
- Day 4 对 causal mask 在 softmax 前生效的原因写得准确。
- Day 5 已经能把 RoPE 的“共同旋转抵消，留下相对角度差”讲出来，这个很关键。

你现在的问题不再是“完全不懂”，而是要防止三类混淆：

- 把 Q/K/V 的直觉解释当成固定语义。
- 把 KV cache 理解成“跳过 attention”。
- 把位置编码误以为能单独带来因果理解。

## 2. Day 3 评价：Multi-Head Attention

你已经掌握：

```text
X -> W_Q/W_K/W_V -> Q/K/V -> QK^T -> softmax -> weighted sum of V
```

特别好的是你写出了：

```text
注意力矩阵第 i 行：token i 对所有 token 的关注权重。
Attention 输出第 i 行：token i 从所有 V 汇总得到的新表示。
```

这个区分非常重要。

需要继续背熟：

```text
Q/K/V 的自然语言解释只是角色直觉，不是人工规定的固定语义。
真实的 Q/K/V 是可学习投影，由训练数据和损失函数塑造。
```

## 3. Day 4 评价：Causal Mask 与 KV Cache

你写得最好的链路是：

```text
未来分数设为 -inf
-> 未来位置不参与 softmax 分母
-> 未来权重为 0
-> 合法位置重新归一化且总和为 1
```

这个可以直接背。

需要注意的细节：

```text
KV cache 省的是历史 token 的重复 K/V 计算和重复处理；
它不是让新 token 不算 attention。
新 token 仍然要计算自己的 Q/K/V，并用 Q 去查询历史 K/V。
```

和 WAM 的连接也很对：

```text
机器人控制天然是因果闭环：当前动作只能基于过去和现在，不能偷看未来真实观测。
```

## 4. Day 5 评价：RoPE / 位置编码

你已经能区分三类注入位置：

```text
Absolute：加到输入 embedding。
Relative bias：加到 attention score。
RoPE：旋转 Q/K。
```

RoPE 这一句很关键：

```text
(Q_i')^T K_j' = Q_i^T R((j - i) theta) K_j
```

可以不死背公式，但一定要背直觉：

```text
RoPE 让 Q/K 的点积和相对位置差有关，而不只是和绝对编号有关。
```

需要继续保留边界意识：

```text
位置编码提供顺序和空间线索，但不会单独让模型理解因果。
因果还需要时间序列、动作信息、状态变化和训练目标。
```

## 5. 三天背诵版

```text
1. Attention 的核心是：Q/K 决定关注权重，V 提供被汇总的内容。
2. `QK^T` 是 token 两两匹配分数，softmax 后每一行是一个 query token 对全部 key token 的权重分布。
3. Multi-head attention 用不同投影子空间并行学习不同关系，不是简单重复计算。
4. Causal mask 在 softmax 前把未来位置设为 -inf，让未来 token 权重变成 0。
5. KV cache 保存每层、每个 head、历史 token 的 K/V，用显存换低延迟。
6. Prefill 处理整个 prompt 并建立 cache；decode 逐 token 生成并追加新 K/V。
7. 纯 attention 没有顺序感，所以需要位置编码。
8. Absolute 加到输入，relative bias 加到分数，RoPE 旋转 Q/K。
9. RoPE 的关键是相对位置差影响 Q/K 点积。
10. WAM 需要文本顺序、图像空间、视频时间、动作顺序和观测动作对齐。
```

## 6. 进入 Day 6 前的建议

Day 6 会学 BPE tokenizer。请带着这个问题学：

```text
为什么模型不直接处理原始文字，而要先把文字切成 token？
```

这会帮助你把前面几天的内容连起来：

```text
原始数据 -> token -> embedding -> attention -> transformer -> 输出预测
```
