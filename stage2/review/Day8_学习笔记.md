# Day 8：DDP 与 Scaling Law 学习笔记

> 学习日期：2026-09-15  
> 主题：数据并行、梯度同步、Global Batch、Scaling Law 与小算力 Baseline 选择

## 1. 今天的目标

- 理解 DDP 为什么复制模型、划分数据并同步梯度。
- 区分 local batch、global batch 和梯度累积。
- 理解模型参数量、数据量和计算量必须匹配。
- 将计算预算用于现实的 VLA/WAM baseline 选择。

## 2. DDP 的一步训练

DDP 是 Distributed Data Parallel，即分布式数据并行。

```text
1. 每张 GPU 保存一份初始参数相同的完整模型，并读取不同的 local batch。
2. 每张 GPU 各自执行 forward/backward，得到不同的局部梯度。
3. All-reduce 汇总并平均各 GPU 的梯度，让每张 GPU 得到相同的同步梯度。
4. 每张 GPU 使用相同梯度执行 optimizer step，因此更新后的参数继续保持一致。
```

需要特别纠正：

```text
All-reduce 同步的是梯度，不是模型参数。
梯度同步后，各卡从相同参数出发并执行相同更新，所以参数保持一致。
```

“数据并行”的含义：

```text
模型完整复制到每张 GPU
+ 不同 GPU 并行处理不同数据
```

它不同于将模型本身拆到多张 GPU 的模型并行、Tensor Parallel、FSDP 或 ZeRO 等方法。

## 3. Local Batch、Global Batch 与梯度累积

```text
global batch
= local batch × GPU 数量 × gradient accumulation steps
```

例如：

```text
GPU 数量 = 4
local batch = 12
gradient accumulation steps = 2
global batch = 4 × 12 × 2 = 96
```

- Local batch：一张 GPU 在一次 forward/backward 中处理的样本数。
- Global batch：一次 optimizer 更新综合使用的全部样本数。
- Gradient accumulation：连续处理多个 micro-batch 并累积梯度，达到指定次数后才更新参数。

Global batch 变大后：

```text
每步处理更多样本
→ 梯度估计通常更平滑、噪声更小
→ 同样数据量对应的 optimizer 更新次数减少
→ 学习率、warmup 和总训练步数需要重新匹配
```

例子：12,800 个训练样本。

```text
global batch = 128：每个 epoch 更新 100 次
global batch = 512：每个 epoch 更新 25 次
```

Batch 放大 4 倍且 warmup 仍为 1,000 steps 时，warmup 阶段会处理 4 倍的数据。学习率线性放大只是一种经验起点，不是无条件成立的规律。

## 4. Scaling Law

Scaling Law 主要研究：

```text
N：模型参数量
D：训练数据量或训练 token 数
C：训练计算量
L：最终 loss / performance
```

非常粗略地理解：

```text
C ∝ N × D
```

固定算力下：

- 模型太大：每步太贵，可处理的数据和训练步数不足，参数得不到充分训练。
- 模型太小：容量成为瓶颈，即使继续增加大量数据，收益也可能逐渐减小。
- 合理匹配：既给模型足够容量，也让它看够数据并完成足够训练。

Scaling Law 是从实验中总结出的经验关系。它帮助估计固定算力下合适的模型和数据规模，但最优比例取决于架构、数据和任务，不是简单固定的 `1:1`。

## 5. 视频 Token 与 Attention 成本

标准 Attention score 矩阵为：

```text
[seq_len, seq_len]
```

所以其元素数随序列长度呈二次增长：

```text
1000 tokens：1000² = 1,000,000
2000 tokens：2000² = 4,000,000
```

Token 数翻倍，score 矩阵大约变为 4 倍。这是平方或二次增长，不是指数增长。

VLA/WAM 可能同时包含文本、图像 patch、视频帧、状态和动作 tokens，因此分辨率、帧数和上下文长度会迅速推高计算和显存成本。

## 6. DDP 的能力边界

DDP 每张 GPU 都保存完整模型。因此，如果模型本身连单张 GPU 都完全放不下，只增加 DDP GPU 数量通常无济于事。

DDP 擅长：

```text
并行处理更多数据
提高训练吞吐
扩大 global batch
```

DDP 不直接擅长：

```text
把一个过大的模型参数和状态拆到多张 GPU
```

后者需要 FSDP、ZeRO、Tensor Parallel 等模型/状态分片方案。

## 7. 小算力 Baseline 选择策略

优先检查：

- 模型参数量与单卡显存需求；
- 是否提供官方预训练 checkpoint；
- 是否有完整官方代码、环境说明和推理脚本；
- 数据是否可获得、评测是否清晰；
- 是否有较小模型、低分辨率或短序列配置；
- 是否支持冻结 backbone、只训 action head、LoRA 等低成本微调。

推荐执行顺序：

```text
1. 使用官方 checkpoint 跑通单样本推理
2. 测量显存、速度和输入输出格式
3. 跑通最小评测闭环
4. 尝试少量数据的小规模微调
5. 最后再增加模型、数据、帧数、分辨率或训练规模
```

核心策略：先跑得通、测得清，再决定是否扩大规模。

## 8. 今日自测修正版

1. 两张 GPU 分别读取不同数据，各自 forward/backward 得到局部梯度；all-reduce 平均梯度；最后每张 GPU 使用相同同步梯度更新模型参数。
2. All-reduce 同步的是梯度。各 GPU 起始参数相同、同步梯度相同并执行相同 optimizer step，因此模型参数保持一致。
3. `4 × 12 × 2 = 96`。Global batch 变大使每步处理更多数据、同样数据量的参数更新次数减少，并改变梯度噪声，所以学习率和训练步数需要重新匹配。
4. Scaling Law 研究模型参数量、训练数据量和计算量的匹配。固定计算量下，模型过大意味着每步更贵、能处理的数据更少，可能无法充分训练参数。
5. 小算力应优先选择单卡可运行、具有官方代码和 checkpoint、数据与评测可获得、支持低成本配置的 baseline；先跑最小推理和评测，再微调和扩展。DDP 每卡仍需完整模型，所以不能直接解决单卡模型放不下的问题。

## 9. 今日 5 句话

1. DDP 在每张 GPU 上保存完整且相同的模型，让不同 GPU 处理不同数据，再通过 all-reduce 同步梯度。
2. Global batch 等于 local batch、GPU 数量和梯度累积步数的乘积；batch 变化后需重新匹配学习率、warmup 和训练步数。
3. Scaling Law 强调模型参数量、训练数据量和计算量需要匹配，固定算力下盲目选择最大模型可能造成训练不足。
4. 视频 token 数翻倍时，标准 Attention score 矩阵约增至 4 倍，因为其成本随序列长度二次增长。
5. 小算力复现应优先官方 checkpoint、单卡可运行、数据和评测清晰的 baseline，先跑通最小闭环，再逐步扩大规模。

## 10. 需要复习的薄弱点

### 10.1 All-reduce 同步梯度，不同步参数

需要立即建立的因果链：

```text
相同参数 + 不同数据
→ 不同局部梯度
→ all-reduce 得到相同同步梯度
→ 相同 optimizer 更新
→ 参数继续相同
```

### 10.2 更新的是参数，不是梯度

梯度是由 backward 计算出的更新依据；optimizer 使用梯度更新模型参数。

### 10.3 二次增长不是指数增长

```text
Attention scores ∝ seq_len²
```

Token 数翻倍对应约 4 倍，而不是数学意义上的指数增长。

### 10.4 Baseline 策略要包含执行顺序

不能只检查参数量和显存，还要检查 checkpoint、官方代码、数据与评测，并按“推理 → 测量 → 最小评测 → 小规模微调 → 扩大规模”推进。

## 11. 过关判断

Day 8 基本过关。Global batch 计算、Scaling Law 和 DDP 单卡显存边界已经掌握；需要重点修正 all-reduce 同步对象。下一次开始前先复述：“DDP 同步梯度；从相同参数出发，用相同梯度更新，所以参数保持一致。”
