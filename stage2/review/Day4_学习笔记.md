# Day 4：Causal Mask 与 KV Cache 学习笔记

> 学习日期：2026-09-10  
> 主题：自回归生成、Causal Mask、KV Cache、Prefill 与 Decode

## 1. 今天的目标

- 理解自回归模型为什么不能看到未来 token。
- 能画出 causal mask，并解释 `-inf → softmax 权重 0`。
- 理解 KV cache 缓存的内容以及不缓存历史 Q 的原因。
- 区分 Prefill 和 Decode，并联系机器人流式控制。

## 2. 自回归生成

自回归模型根据过去和当前已有的 token，逐步预测下一个 token：

```text
已有：机器人
预测：拿起

已有：机器人 拿起
预测：红色

已有：机器人 拿起 红色
预测：方块
```

训练时完整序列已经存在，但预测某个位置时仍不能利用未来答案。否则会发生信息泄漏，而且部署时未来 token 尚不存在，造成训练条件与真实推理条件不一致。

## 3. Causal Mask

四个 token 的可见性矩阵：

```text
            Key
          t1 t2 t3 t4
Query t1  1  0  0  0
      t2  1  1  0  0
      t3  1  1  1  0
      t4  1  1  1  1
```

- 第 `i` 行表示第 `i` 个 query token。
- 第 `j` 列表示第 `j` 个 key token。
- `1` 表示允许关注，`0` 表示禁止关注。
- 每个 token 只能看到自己和过去位置，不能看到未来位置。

带 causal mask 的 Attention：

```text
scores = QK^T / sqrt(d_k)
masked_scores = scores + causal_mask
weights = softmax(masked_scores)
output = weights V
```

数值形式的 mask 在合法位置加 `0`，在未来位置加 `-inf`：

```text
原始分数：[2.1, 0.8, 3.4, 1.6]
Mask：    [0,   0,   -inf, -inf]
处理后：  [2.1, 0.8, -inf, -inf]
softmax： [0.79, 0.21, 0, 0]
```

必须在 softmax 前屏蔽未来位置，原因是：

- 未来位置不能参与 softmax 的分母。
- 未来位置的最终权重严格为 0。
- 所有合法位置重新归一化，权重总和保持为 1。

如果先 softmax 再简单置零，未来位置已经影响过分母，剩余权重之和也不再是 1，除非额外重新归一化。

训练时可以一次并行处理完整 prompt；causal mask 限制的是信息可见性，不等于必须逐 token 执行矩阵计算。

## 4. KV Cache

KV cache 保存：

```text
每一层
× 每一个 Attention head
× 所有历史 token
× 对应的 K 和 V
```

生成过程中，历史 token 的 K/V 会被未来 token 反复查询，因此值得缓存。历史 Q 通常只在对应 token 作为当前查询者时使用一次；未来会产生新的 Q，不需要让新 token 使用历史 Q 发起查询。

使用 cache 后，新 token 仍然需要：

1. 计算自己的 Q、K、V。
2. 用自己的 Q 与历史和当前 K 计算 Attention 权重。
3. 按权重汇总历史和当前 V。
4. 将自己的 K/V 追加到每一层的 cache，供后续 token 使用。

KV cache 省去的是历史 token 的重复投影和重复处理，不会取消新 token 的 Attention 计算。它用更多显存换取更低的重复计算量和生成延迟。

## 5. Prefill 与 Decode

| 对比项 | Prefill | Decode |
|---|---|---|
| 处理对象 | 整个已有 prompt | 每轮新加入的一个 token |
| token 间执行方式 | 可对 prompt 多个位置并行计算 | 不同生成步骤之间必须串行 |
| cache 操作 | 创建所有 prompt token 的 K/V cache | 读取历史 cache，并追加新 token 的 K/V |
| 主要特点 | 一次处理大量已有上下文 | 逐 token 生成，对延迟和显存带宽敏感 |

例子：prompt 有 100 个 token。Prefill 后，每层、每个 head 都有这 100 个 token 的 K/V。模型预测出第 101 个 token 后，当它被送入模型用于预测下一步时，计算并追加其 K/V，cache 长度变为 101。

## 6. 与机器人自回归控制的关系

- Causal mask 保证动作预测只依赖当前及历史观测、语言、状态和动作，不偷看未来真实状态。
- KV cache 复用历史 K/V，降低每个新动作 token 的重复计算和响应延迟。
- 对实时机器人而言，更低的 decode 延迟有助于提高控制更新速度。
- KV cache 不能代替新的传感器观测；环境变化后仍需把新观测编码并加入上下文。
- 并非所有 VLA/WAM 都逐 token 自回归输出动作，但采用自回归结构时会面临这些问题。

## 7. 今日自测修正版

1. 四 token causal mask 是下三角矩阵：`1000 / 1100 / 1110 / 1111`。
2. 在 softmax 前把未来分数设为 `-inf`，可以使未来位置不进入归一化分母、最终权重严格为 0，同时让合法权重重新归一化为总和 1。
3. KV cache 保存每层、每个 head、所有历史 token 的 K/V。历史 K/V 会被未来 Q 反复查询，历史 Q 通常不会被未来步骤复用。
4. Prefill 并行处理整个已有 prompt 并建立 cache；Decode 在生成步骤之间逐 token 串行，读取历史 cache，计算并追加新 token 的 K/V。
5. Causal mask 防止机器人模型偷看未来，KV cache 减少历史计算的重复执行，从而降低生成动作的延迟。

## 8. 今日 5 句话

1. 自回归模型根据过去和当前已有 token 预测下一个 token，训练时也必须禁止未来信息泄漏。
2. Causal mask 在 softmax 前把未来位置的分数设为 `-inf`，使其权重为 0，并让合法位置的权重总和保持为 1。
3. KV cache 保存每层、每个 head 中所有历史 token 的 K/V，因为它们会被未来 token 的 Q 反复查询。
4. Prefill 并行处理整个 prompt 并建立 KV cache，Decode 则逐步处理新 token、读取 cache 并追加新的 K/V。
5. 在自回归机器人模型中，causal mask 保证因果正确性，KV cache 则通过复用历史计算降低动作生成延迟。

## 9. 需要复习的薄弱点

### 9.1 Mask 必须在 softmax 前生效的完整原因

当前回答是“为了不影响 softmax”，方向正确但不够具体。需要能够复述：

```text
未来分数设为 -inf
→ 未来位置不参与 softmax 分母
→ 未来权重为 0
→ 合法位置重新归一化且总和为 1
```

### 9.2 KV cache 的层级范围

不能只记“缓存每个 token 的 K/V”，还要带上：

```text
每一层 × 每一个 head × 每一个历史 token 的 K/V
```

### 9.3 Decode 的并行性表述

“Decode 不并行”是简化说法。准确地说，不同生成 token 的步骤存在依赖，因此必须串行；单个 decode 步骤内部的矩阵、多个 head 和硬件计算仍然可以并行。

## 10. 过关判断

Day 4 基本过关。已经能画 causal mask、说明 KV cache 的缓存范围、区分 Prefill 与 Decode，并联系机器人中的因果性和推理延迟。下一次开始前重点复述 mask 在 softmax 前生效的完整因果链。
