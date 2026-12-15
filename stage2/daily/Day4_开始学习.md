# Day 4：Causal Mask 与 KV Cache

> 今日目标：理解自回归 Transformer 为什么不能偷看未来，以及为什么 KV cache 能让生成更快。今天的关键词是“顺序生成”和“复用历史计算”。

## 1. 今天要回答的问题

```text
Causal mask 在 mask 什么？
为什么语言模型生成时不能看未来 token？
KV cache 缓存的是什么，为什么能加速？
Prefill 和 decode 有什么区别？
```

## 2. 今日资料

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

建议今天看 attention mask、inference、KV cache 相关内容。

## 3. 2 小时安排

### 0-25 分钟：理解自回归生成

自回归语言模型的目标：

```text
根据前面的 token，预测下一个 token。
```

例子：

```text
输入：机器人 拿起 红色
预测：方块
```

训练时一句话是完整给模型的，但模型在预测第 `t` 个 token 时，只允许看 `t` 之前的 token。

原因：

```text
如果模型训练时能看到未来答案，它会学会作弊；
真正生成时未来 token 还不存在，所以训练和推理会不一致。
```

### 25-55 分钟：画 5-token causal mask

假设有 5 个 token：

```text
t1 t2 t3 t4 t5
```

第 1 个 token 只能看自己。
第 2 个 token 能看 t1、t2。
第 3 个 token 能看 t1、t2、t3。

可见性矩阵：

```text
        key:  t1  t2  t3  t4  t5
query t1     1   0   0   0   0
query t2     1   1   0   0   0
query t3     1   1   1   0   0
query t4     1   1   1   1   0
query t5     1   1   1   1   1
```

其中：

```text
1 = 可以看
0 = 不可以看
```

在代码里，不能看的位置通常会加一个很大的负数：

```text
masked_score = -inf
softmax(-inf) = 0
```

逐步解释：

1. attention score 原本是每个 query 对每个 key 的分数。
2. causal mask 把未来位置的分数改成 `-inf`。
3. softmax 后这些位置权重变成 0。
4. 于是当前 token 无法从未来 token 的 V 中拿信息。

任务：

- 自己画一个 4-token causal mask。
- 解释：为什么 mask 作用在 `QK^T` 分数上，而不是直接删掉 token？

### 55-85 分钟：理解 KV cache

生成时，如果每次都从头算，会浪费。

例子：

```text
已经生成：A B C
现在要生成：D
```

普通做法：

```text
重新计算 A、B、C、D 的所有 K/V
```

KV cache 做法：

```text
以前已经算过 A、B、C 的 K/V，就缓存起来。
新一步只算 D 的 Q/K/V，然后让 D 的 Q 去 attend 历史 K/V。
```

缓存的是：

```text
每一层、每一个 head、历史 token 的 K 和 V。
```

不缓存 Q 的原因：

```text
Q 主要用于当前 token 主动查询历史信息。
历史 token 的 Q 以后通常不会再被用来生成新 token。
但历史 token 的 K/V 会被未来 token 反复查询，所以值得缓存。
```

### 85-105 分钟：Prefill vs Decode

Prefill：

```text
一次性处理 prompt 中已有的所有 token。
```

例子：

```text
prompt = "请控制机器人拿起红色方块"
```

模型先把整个 prompt 过一遍，建立所有层的 KV cache。

Decode：

```text
每次只生成一个新 token，并把这个新 token 的 K/V 追加到 cache。
```

对比表：

| 阶段 | 输入 | 主要任务 | 是否建立 / 更新 cache |
|---|---|---|---|
| Prefill | 整段 prompt | 处理上下文 | 建立 cache |
| Decode | 最新 token | 逐步生成 | 追加 cache |

### 105-120 分钟：联系 VLA / WAM

对机器人控制来说，因果性很重要：

```text
机器人在 t 时刻做动作，只能基于过去和现在的观测，不能使用未来真实观测。
```

KV cache 的意义：

```text
控制系统通常需要低延迟。
如果每一步都重算全部历史，推理太慢。
KV cache 可以复用历史上下文，让流式决策更现实。
```

## 4. 今日输出物

### 4.1 4-token causal mask

```text
        key:  t1  t2  t3  t4
query t1
query t2
query t3
query t4
```

### 4.2 Causal mask 解释

```text
Causal mask 的作用是：
```

### 4.3 KV cache 解释

```text
KV cache 缓存的是：
为什么缓存 K/V 而不是主要缓存 Q：
```

### 4.4 Prefill / Decode 对比

| 阶段 | 输入 | 做什么 | 和 KV cache 的关系 |
|---|---|---|---|
| Prefill |  |  |  |
| Decode |  |  |  |

## 5. 今日自测

1. causal mask 为什么能阻止模型偷看未来？
2. 为什么训练时明明有完整句子，也要 mask 未来 token？
3. KV cache 缓存的是哪两个东西？
4. 为什么不主要缓存 Q？
5. prefill 和 decode 最大区别是什么？
6. 为什么这些概念对 WAM / 机器人控制重要？

## 6. 过关标准

- 能画出 4-token 或 5-token causal mask。
- 能解释 mask 如何通过 `-inf -> softmax 0` 生效。
- 能说清 KV cache 缓存 K/V 的原因。
- 能把 causal / streaming 和机器人闭环控制联系起来。
