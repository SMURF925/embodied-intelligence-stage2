# Stage 2.5 Day 3 课前复习：RoPE 与 KV Cache

> 今天解决两个不同问题：RoPE 让 Attention 感知位置，KV Cache 让逐 token 生成不再重复计算过去的 K/V。

## 1. 为什么 Day 2 还不知道顺序

Day 2 的 Q/K/V 投影对每个 token 使用同一组参数。如果不加任何位置信息，
模型只知道 token 的内容特征，不知道它位于第 0、第 1 还是第 100 个位置。

RoPE（Rotary Position Embedding）不是把一个位置向量直接加到 `X` 上，
而是在 Q/K 的每对特征维度上做旋转。

## 2. 先看二维旋转

先把二维向量写成普通列表：

```text
旋转前：[x0, x1]
旋转角度：angle
```

旋转后的两个数分别是：

```text
new_x0 = x0 * cos(angle) - x1 * sin(angle)
new_x1 = x0 * sin(angle) + x1 * cos(angle)

旋转后：[new_x0, new_x1]
```

例如把 `[1,0]` 旋转 90 度：

```text
cos(90°) = 0
sin(90°) = 1

x'_0 = 1*0 - 0*1 = 0
x'_1 = 1*1 + 0*0 = 1

[1,0] -> [0,1]
```

## 3. 旋转不改变向量长度

二维向量长度的平方是：

```text
length_squared = x0*x0 + x1*x1
```

把旋转后的两个数代入：

```text
new_length_squared
= new_x0*new_x0 + new_x1*new_x1

= (x0*cos - x1*sin)^2
  + (x0*sin + x1*cos)^2
```

展开后，一个交叉项是 `-2*x0*x1*cos*sin`，另一个是
`+2*x0*x1*sin*cos`，它们正好抵消。剩下：

```text
new_length_squared
= x0*x0 * (cos*cos + sin*sin)
  + x1*x1 * (sin*sin + cos*cos)

因为 cos*cos + sin*sin = 1，所以：

new_length_squared = x0*x0 + x1*x1
```

因此 RoPE 改变方向，但不改变每对特征的长度。

## 4. 从二维到 `head_dim`

如果 `head_dim=8`，则把特征两两分组：

```text
(0,1) (2,3) (4,5) (6,7)
```

第 `pair_index` 对特征在 `position` 位置使用的角度：

```text
frequency = 10000 ** (-2 * pair_index / head_dim)
angle = position * frequency
```

例如 `head_dim=8`，共有 4 对特征：

```text
pair_index = 0, 1, 2, 3

第 0 对的 frequency = 10000 ** ( 0 / 8)
第 1 对的 frequency = 10000 ** (-2 / 8)
第 2 对的 frequency = 10000 ** (-4 / 8)
第 3 对的 frequency = 10000 ** (-6 / 8)
```

这里最容易混淆的是 `pair_index` 和 `position`：

```text
pair_index：一个 token 的特征向量中，当前是第几对特征
position：当前 token 在序列中的位置
```

`head_dim=8` 时，每个 token 永远只有这 4 对特征：

```text
pair 0: 维度 (0,1)
pair 1: 维度 (2,3)
pair 2: 维度 (4,5)
pair 3: 维度 (6,7)
```

新 token 进来时，新增的是序列位置，不是特征维度。所以 pair 仍然是 `0,1,2,3`，
不会出现 `pair_index=4` 和指数 `-8/8`。

当 `head_dim=8` 时，四个频率约为：

```text
frequency 0 = 1
frequency 1 = 0.1
frequency 2 = 0.01
frequency 3 = 0.001
```

如果 cache 里已经有位置 `0,1,2,3,4` 的 5 个 token，新 token 的 `position=5`。
新 token 在四对特征上的旋转角度是：

```text
pair 0 angle = position * frequency 0 = 5 * 1     = 5
pair 1 angle = position * frequency 1 = 5 * 0.1   = 0.5
pair 2 angle = position * frequency 2 = 5 * 0.01  = 0.05
pair 3 angle = position * frequency 3 = 5 * 0.001 = 0.005
```

可以把 frequency 理解为“每对特征的旋转速度”，把 position 理解为“已经走了多少步”：

```text
旋转角度 = 位置 * 旋转速度
```

- `position` 越大，旋转角度随位置变化；
- 不同特征对使用不同频率；
- `position=0` 时所有角度都是 0，因此向量不变。

## 5. 为什么旋转 Q/K，通常不旋转 V

Attention 权重来自 `QK^T`。对位置 `m` 的 Q 和位置 `n` 的 K 旋转后再点积，
匹配结果会包含与 `m-n` 有关的相对位置信息。

V 是权重确定后实际取回的内容。本实验按标准 RoPE 路线只旋转 Q/K。

## 6. KV Cache 解决什么

生成模型每次只产生一个新 token。如果没有 cache：

```text
第 1 步：计算 token 0
第 2 步：重新计算 token 0,1
第 3 步：重新计算 token 0,1,2
...
```

过去 token 的 K/V 在模型参数不变时不会改变，因此可以保存并复用：

```text
prefill：一次计算 prompt 的 Q/K/V，保存 K/V
decode：只计算新 token 的 Q/K/V，把新 K/V 追加到 cache
```

cache 张量的形状：

```text
K cache: [B,H,T,D_h]
V cache: [B,H,T,D_h]
```

## 7. 为什么通常不缓存 Q

生成下一个 token 时，只需要“新 token 的 Query”去查询所有过去的 Key，
再对过去的 Value 加权。过去 token 的 Query 已经完成任务，后续不需要复用。

## 8. RoPE 与 Cache 的关键交叉点

假设 cache 已有 5 个 token，新 token 的位置必须是 5，不能重新从 0 开始。

```text
past_len = cache.seq_len
new positions = past_len ... past_len + new_len - 1
```

K 应先用正确的绝对位置旋转，然后存入 cache。这样旧 K 不需要每次重新旋转。

## 9. Cache 不是把所有计算变成常数

KV Cache 避免了过去 token 的 K/V 投影和多层网络重算，但新 Q 仍要与所有已缓存 K 比较。
序列越长，cache 占用的显存也越多。

## 10. 资料

- RoPE 原论文：https://arxiv.org/abs/2104.09864
- Hugging Face KV Cache 官方说明：https://huggingface.co/docs/transformers/main/kv_cache
- Stanford CS336：https://cs336.stanford.edu/

今天不需要通读论文。原论文只看 RoPE 二维旋转示意和位置角度的部分即可。

## 11. Warm-up

运行：

```bash
python -m stage2_5.labs.day03_warmup
```

回答：

1. `[1,0]` 旋转 90 度后是什么？
2. 旋转前后的向量长度是否变化？
3. 生成长度 5 的序列，无 cache 共处理多少次 token 投影，有 cache 是多少？
4. 为什么缓存 K/V，但通常不缓存过去的 Q？
5. cache 已有 5 个 token 时，新 token 的 RoPE 位置应该是多少？
