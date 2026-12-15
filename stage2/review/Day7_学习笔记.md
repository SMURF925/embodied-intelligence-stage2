# Day 7：AdamW、混合精度、Loss Scaling 与梯度裁剪学习笔记

> 学习日期：2026-09-14  
> 主题：大模型训练中的参数更新、显存效率和数值稳定性

## 1. 今天的目标

- 理解 AdamW 中 Adam 更新与 weight decay 的分工和“解耦”。
- 理解 FP32、FP16、BF16 与混合精度训练的基本权衡。
- 理解 loss scaling 主要保护 FP16 小梯度。
- 理解 global norm gradient clipping 如何限制过大更新。
- 将这些训练技术联系到大型 VLA/WAM。

## 2. AdamW

简化更新公式：

```text
w <- w - lr * AdamUpdate(g) - lr * weight_decay * w
```

也可写成：

```text
w <- (1 - lr * weight_decay) * w - lr * AdamUpdate(g)
```

各部分作用：

- `AdamUpdate(g)`：根据当前梯度和历史梯度的一阶、二阶统计，为不同参数形成自适应更新。
- `lr * AdamUpdate(g)`：根据训练 loss 改进模型预测。
- `weight_decay * w`：按参数当前大小施加收缩，使参数持续受到向 0 拉回的作用。

即使某一步 `g=0`，只要 `w` 和 weight decay 非零，参数仍会因衰减而向 0 缩小。

### 2.1 “解耦”的准确含义

把 L2 项直接加入梯度：

```text
AdamUpdate(g + lambda * w)
```

会让 `lambda*w` 一起进入 Adam 的动量统计和自适应缩放，使实际收缩受到梯度历史影响。

AdamW 则执行：

```text
AdamUpdate(g) + 独立的 lambda*w 收缩
```

所以“解耦”表示 weight decay 不进入 Adam 的动量与自适应缩放流程。它不表示两项对最终参数完全互不影响；两项最终都会改变同一个参数 `w`。

核心记忆：

```text
Adam：根据梯度决定如何学习。
Weight decay：在 Adam 外独立收缩参数。
```

## 3. 混合精度

常见浮点格式：

```text
FP32：32 bit，约 4 bytes
FP16：16 bit，约 2 bytes
BF16：16 bit，约 2 bytes
```

混合精度的直觉：

```text
大量适合低精度的矩阵计算使用 FP16/BF16；
对数值敏感的计算、累积、主参数或优化器状态按实现保留 FP32。
```

收益：

- 张量存储更小，降低激活值、部分参数和梯度的显存占用。
- 减少 GPU 内存传输量和带宽压力。
- 利用 GPU 的低精度矩阵单元提高吞吐量。
- 允许更大 batch、更长序列或更大模型。

需要修正：低精度通常没有减少模型数学上所需的矩阵乘法次数，而是更高效地执行相同类型的运算。

风险：

- underflow：非常小的数被舍入为 0；
- overflow：过大的数变成 `inf`；
- 舍入误差：有效数字较少；
- 后续计算可能出现 `NaN`。

BF16 的指数范围接近 FP32，比 FP16 更不容易出现范围相关的 overflow/underflow，但有效精度较粗，仍然存在舍入和训练稳定性问题。

## 4. Loss Scaling

Loss scaling 主要解决 FP16 小梯度 underflow：

```text
原始 loss L
→ 乘 scale S
→ backward 得到 Sg
→ optimizer step 前除以 S
→ 恢复真实梯度 g
```

公式：

```text
d(SL)/dw = S * dL/dw = Sg
```

放大 loss 的目的，是让很小的梯度暂时进入 FP16 能表示的范围，避免被舍入为 0。更新前除以 `S`，是为了恢复真实梯度，避免更新量被错误放大 `S` 倍。

必须修正：loss scaling 主要防止的是小梯度下溢，而不是“防止 loss 数值溢出”。如果 scale 设置过大，反而可能导致梯度 overflow。

Dynamic loss scaling：

```text
检测到 inf/NaN
→ 跳过当前 optimizer step
→ 降低 scale
→ 后续迭代继续尝试
```

如果持续稳定，则可以逐步提高 scale，在防止 underflow 和避免 overflow 之间寻找平衡。

## 5. Gradient Clipping

Global norm clipping 先计算所有梯度的整体 L2 范数：

```text
||g|| = sqrt(g1^2 + g2^2 + ... + gn^2)
```

若阈值为 `C`：

```text
||g|| <= C：保持不变
||g|| > C：g_clipped = g * C / ||g||
```

例子：

```text
||g|| = 50
C = 5
缩放系数 = 5/50 = 0.1
```

所有梯度乘同一个正数，因而大致保持原有方向和分量比例，只缩小整体更新步长。

它主要防止过大的有限梯度或梯度爆炸导致单步更新失控。若梯度已经是 `inf/NaN`，简单裁剪通常不能恢复有效数值。

阈值过小会导致几乎每一步都被裁剪，使有效更新长期过小，训练变慢甚至学不动。

## 6. 一次混合精度训练步骤

```text
1. Forward（大量矩阵计算使用 FP16/BF16）
2. Compute loss
3. Scale loss（主要用于 FP16）
4. Backward
5. Unscale gradients
6. Check inf/NaN
7. Gradient clipping
8. AdamW optimizer step
```

先 unscale 再 clipping，才能让裁剪阈值对应真实梯度尺度。

## 7. 与 VLA/WAM 的关系

大型 VLA/WAM 常包含视觉编码器、视频/语言/动作长序列、多模态损失和大量激活值，因此训练成本和数值稳定性压力很大：

- AdamW：提供自适应参数更新和独立权重衰减。
- Mixed precision：降低显存与带宽压力，提高训练吞吐。
- Loss scaling：保护 FP16 小梯度。
- Gradient clipping：限制异常大的单步更新。

这些技术主要改善训练过程，不直接改变模型结构，也不自动保证模型能力更强；它们让既定模型更有机会被稳定、高效地训练出来。

## 8. 今日自测修正版

1. Adam 根据当前和历史梯度统计自适应调整参数更新；weight decay 独立将参数向 0 缩小。“解耦”表示衰减项不进入 Adam 的动量和自适应缩放，而不是两者对最终参数完全互不影响。
2. FP16/BF16 每个数占用更少存储，并可利用 GPU 低精度计算单元提高吞吐；风险包括 underflow、overflow、舍入误差和 `inf/NaN`。
3. Loss scaling 放大 loss，使 FP16 小梯度不易下溢为 0；更新前再除以 scale，恢复真实梯度，避免错误放大学习步长。
4. Gradient clipping 防止过大梯度或梯度爆炸导致单步更新失控；阈值过小会频繁裁剪，使模型难以有效学习。
5. 这些技术改善的是训练过程。大型 VLA/WAM 显存和计算成本高、数值链路复杂，因此需要它们提高吞吐、稳定性和训练可行性。

## 9. 今日 5 句话

1. AdamW 使用 Adam 根据梯度进行自适应更新，并在 Adam 外独立执行 weight decay，使衰减不进入动量与自适应缩放。
2. 混合精度让大量张量和矩阵计算使用 FP16/BF16，以降低显存和带宽压力并利用低精度硬件提高吞吐。
3. Loss scaling 暂时放大 loss 和梯度以防止 FP16 小梯度 underflow，更新前必须缩回真实尺度。
4. Global norm clipping 在梯度范数超过阈值时整体缩小梯度，尽量保留方向，同时避免单步更新过大。
5. 这些技术不改变 VLA/WAM 的核心结构，而是让大规模多模态模型更稳定、更高效地完成训练。

## 10. 需要复习的薄弱点

### 10.1 AdamW 的“解耦”不是互不影响

准确说法：

```text
任务梯度进入 Adam 的动量与自适应缩放；
weight decay 在 Adam 外直接作用于参数。
```

二者都会改变最终参数，只是计算路径分开。

### 10.2 Loss scaling 解决 underflow

需要立即纠正的记忆：

```text
不是：放大 loss 防止 loss 溢出
而是：放大 loss/梯度，防止 FP16 小梯度下溢为 0
```

scale 过大反而可能造成 overflow。

### 10.3 Mixed precision 并非减少数学运算次数

它主要通过更小的数据存储、更低的内存带宽和专用硬件吞吐提高效率，而不是从算法上删除矩阵乘法。

### 10.4 Loss scaling 与 Gradient clipping 的边界

```text
Loss scaling：保护过小的 FP16 梯度。
Gradient clipping：限制过大的有限梯度。
```

## 11. 过关判断

Day 7 基本过关。AdamW、混合精度和梯度裁剪的主要作用已经建立；loss scaling 的目标仍需重点复习。下一次开始前先复述“防 underflow、更新前 unscale、scale 过大可能 overflow”。
