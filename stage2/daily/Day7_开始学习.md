# Day 7：AdamW、混合精度、梯度裁剪

> 今日目标：理解训练工程里三个常见工具分别解决什么问题。今天不追求优化器推导，只要知道 AdamW、mixed precision、gradient clipping 的作用边界。

## 1. 今天要回答的问题

```text
AdamW 和普通 weight decay 的直觉是什么？
混合精度为什么能省显存？
loss scaling 解决什么问题？
梯度裁剪防止什么？
```

## 2. 今日资料

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

建议看 optimization / training stability / mixed precision 相关内容。

## 3. 2 小时安排

### 0-30 分钟：AdamW 直觉

训练时参数更新可以粗略理解为：

```text
w <- w - lr * update
```

加入 weight decay：

```text
w <- w - lr * update - lr * weight_decay * w
```

逐步解释：

1. `w` 是参数。
2. `lr` 是学习率。
3. `update` 是优化器根据梯度算出的更新方向。
4. `lr * update` 是按梯度让模型变好。
5. `lr * weight_decay * w` 是把参数往 0 拉，防止参数过大。

AdamW 的重点：

```text
把 weight decay 从 Adam 的自适应梯度更新里解耦出来。
```

一句话：

```text
AdamW = Adam 的自适应更新 + 更干净的权重衰减。
```

### 30-65 分钟：混合精度

常见精度：

```text
fp32：更稳，但占显存更多。
fp16 / bf16：更省显存，计算更快，但数值范围和精度有限。
```

混合精度的直觉：

```text
能用低精度算的地方用 fp16/bf16，
需要稳定的地方保留 fp32。
```

好处：

- 显存更省。
- 训练更快。
- 可以放更大 batch 或更大模型。

风险：

- fp16 可能 underflow，也就是很小的梯度变成 0。
- 数值不稳定时 loss 可能 NaN。

### 65-90 分钟：loss scaling

loss scaling 用来解决 fp16 小梯度容易变成 0 的问题。

直觉步骤：

```text
原始 loss
-> 乘一个 scale，变大
-> 反向传播，梯度也变大
-> optimizer 更新前，再把梯度除以 scale
```

逐步解释：

1. fp16 表示小数的能力有限。
2. 很小的梯度可能被舍入成 0。
3. 先把 loss 放大，可以让梯度也变大，避免消失在 fp16 精度里。
4. 更新参数前再缩回来，不改变真实梯度含义。

bf16 通常比 fp16 更不容易 underflow，但精度也有自己的限制。

### 90-110 分钟：梯度裁剪

梯度裁剪防止梯度爆炸。

常见形式：

```text
如果 ||g|| > threshold，就把 g 缩小到 threshold 范围内。
```

直觉：

```text
方向尽量保留，步子别迈太大。
```

它不是让模型一定更聪明，而是让训练不要因为某一步梯度过大而崩掉。

### 110-120 分钟：联系 WAM

VLA / WAM 常常很大，还涉及多模态和长序列：

- AdamW 帮助优化大模型。
- 混合精度降低显存压力。
- 梯度裁剪提高训练稳定性。

## 4. 今日输出物

### 4.1 三件套表格

| 技术 | 解决什么问题 | 核心直觉 | 可能的坑 |
|---|---|---|---|
| AdamW |  |  |  |
| Mixed precision |  |  |  |
| Loss scaling |  |  |  |
| Gradient clipping |  |  |  |

### 4.2 公式解释

```text
w <- w - lr * update - lr * weight_decay * w
```

逐步解释：

1. 
2. 
3. 
4. 

### 4.3 和 VLA / WAM 的关系

```text
训练工程对 WAM 重要，因为：
```

## 5. 今日自测

1. AdamW 中 weight decay 的直觉是什么？
2. 混合精度为什么能省显存？
3. loss scaling 为什么先放大再缩回？
4. 梯度裁剪主要防止什么？
5. 这些技术是改变模型结构，还是改善训练过程？

## 6. 过关标准

- 能区分 AdamW、mixed precision、loss scaling、gradient clipping。
- 能解释 weight decay 更新项。
- 能说出 mixed precision 的收益和风险。
- 能把训练稳定性和大规模 VLA/WAM 联系起来。
