# Day 23：π0、Action Expert 与 Flow Matching

> 今日目标：理解 VLA 的 Vision Encoder、VLM Backbone、Action Head 三段式，并逐步推导 π0 如何从噪声生成连续 action chunk。

## 1. 今天要回答的问题

```text
为什么 VLM 不能直接天然输出高频连续动作？
π0 的 action expert 负责什么？
Flow matching 训练目标在预测什么？
为什么 action head 会决定精度、延迟和动作多模态能力？
```

## 2. 今日资料

- π0 论文：https://arxiv.org/abs/2410.24164
- π0 HTML：https://arxiv.org/html/2410.24164
- openpi：https://github.com/Physical-Intelligence/openpi
- π0 开源说明：https://www.pi.website/blog/openpi
- FAST：https://www.pi.website/research/fast

重点读 π0 论文的模型结构、flow matching 公式和 inference，不要求通读全部实验。

## 3. VLA 三段式

```text
图像观察
-> Vision Encoder
-> visual embeddings

visual embeddings + language tokens
-> VLM / LLM Backbone
-> 语义与场景表示

语义表示 + proprioception
-> Action Head / Action Expert
-> action chunk
```

π0 使用预训练 VLM 获得视觉语言知识，再加入专门处理机器人 state/action tokens 的 action expert。

## 4. 为什么需要 Action Head

语言 token 是离散符号，而机器人动作通常是连续向量：

\[
a_t=[\Delta x,\Delta y,\Delta z,\Delta r_x,\Delta r_y,\Delta r_z,g]
\]

动作 head 决定：

- 连续动作还是离散 token；
- 单步动作还是 action chunk；
- 能否表示多个合理动作模式；
- 训练使用 MSE、cross-entropy、diffusion 还是 flow matching；
- 推理需要一次前向、逐 token 解码还是多步积分。

因此 backbone 相同，action head 不同，控制精度、训练速度和部署延迟也可能完全不同。

## 5. π0 的 Action Chunk

π0 建模：

\[
p(A_t\mid o_t)
\]

其中：

\[
A_t=[a_t,a_{t+1},\ldots,a_{t+H-1}]
\]

`A_t` 是未来 `H` 步动作组成的 chunk。一次生成一段动作可以减少每个控制步都调用大模型的成本，也能让模型学习一段运动的协调结构。

## 6. Flow Matching：逐步推导

### 6.1 构造噪声动作

采样真实动作 chunk `A` 和高斯噪声：

\[
\epsilon\sim\mathcal N(0,I)
\]

在 flow 时间 `tau` 构造插值：

\[
A^\tau=\tau A+(1-\tau)\epsilon,\qquad \tau\in[0,1]
\]

检查两个端点：

```text
tau = 0：A^0 = epsilon，是纯噪声。
tau = 1：A^1 = A，是真实动作。
```

### 6.2 目标速度

从噪声走向真实动作的理想方向为：

\[
u=A-\epsilon
\]

因为线性路径对 `tau` 求导：

\[
\frac{dA^\tau}{d\tau}=A-\epsilon
\]

### 6.3 训练损失

网络根据 noisy action、观察和 `tau` 预测速度场：

\[
v_\theta(A^\tau,o,\tau)
\]

用平方误差逼近真实方向：

\[
\mathcal L_{FM}
=\mathbb E\left[\|v_\theta(A^\tau,o,\tau)-(A-\epsilon)\|_2^2\right]
\]

直觉：不是直接一次猜出动作，而是学习“当前噪声动作应该往哪个方向移动”。

### 6.4 推理积分

从纯噪声开始：

\[
A^0\sim\mathcal N(0,I)
\]

使用 Euler 更新：

\[
A^{\tau+\delta}=A^\tau+\delta v_\theta(A^\tau,o,\tau)
\]

重复若干步直到 `tau=1`，得到连续 action chunk。

## 7. Flow Matching 与 FAST 预览

| 方案 | 动作表示 | 训练目标 | 推理方式 |
|---|---|---|---|
| π0 Flow | 连续 noisy action chunk | 速度场 MSE | 多步积分 |
| π0-FAST | DCT + 量化 + BPE tokens | next-token cross-entropy | AR token 解码 |

FAST 的详细比较留到 Day25。今天先记：flow 保持连续动作表达，FAST 把动作压成适合语言模型训练的离散 tokens。

## 8. 2 小时安排

### 0-30 分钟：画 π0 架构

标出图像、语言、proprioception、action expert 和 action chunk。

### 30-70 分钟：手推 Flow Matching

取一维例子 `A=2`、`epsilon=-1`、`tau=0.25`：计算 `A^tau` 和目标速度 `u`。

### 70-95 分钟：推理更新

假设模型每一步都准确输出 `v=3`，从 `A^0=-1` 开始，用 `delta=0.25` 写出四次 Euler 更新。

### 95-110 分钟：Action Head 取舍

比较连续 flow、普通离散 bin 和 FAST 在精度、速度、训练方式上的差别。

### 110-120 分钟：历史复习

用四元组描述 π0：Coupling、Generation、Representation、Usage。

## 9. 今日输出物

### 9.1 π0 数据流图

```text
images + language + robot state
->
-> VLM backbone
->
-> continuous action chunk
```

### 9.2 手算

```text
A = 2, epsilon = -1, tau = 0.25
A^tau =
u =
四次 Euler 更新 =
```

### 9.3 150 字回答

```text
Action head 为什么是 VLA 的关键设计点：
```

## 10. 今日自测

1. `tau=0` 和 `tau=1` 分别代表什么？
2. 为什么目标速度是 `A-epsilon`？
3. Flow matching 训练和推理分别做什么？
4. Action chunk 为什么能降低调用频率，又有什么开环风险？
5. π0 为什么不只是“在 VLM 后接一个线性回归层”？

## 11. 过关标准

- 能画出 π0 三段式架构。
- 能手算线性 flow 路径和 Euler 更新。
- 能解释 action expert 的职责。
- 能从精度、多模态、训练和延迟说明 action head 的重要性。

