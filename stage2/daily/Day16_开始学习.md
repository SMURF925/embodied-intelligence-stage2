# Day 16：Genie 与 Latent Action Model

> 今日目标：理解 Genie 如何从没有动作标签的视频里发现离散 latent action，并把它作为可交互世界模型的控制接口。

## 1. 今天要回答的问题

```text
没有动作标签，模型凭什么学习“动作”？
Genie 的三个核心模块各做什么？
VQ 为什么能把连续变化压成离散 latent action？
latent action 为什么可控，却不一定是机器人可执行动作？
```

## 2. 今日资料

- Genie 论文：https://arxiv.org/abs/2402.15391
- Genie HTML 版：https://arxiv.org/html/2402.15391
- Genie 项目页：https://sites.google.com/view/genie-2024/
- 中文精读：https://zhuanlan.zhihu.com/p/686215795

阅读顺序：先看摘要和架构图，再找 `video tokenizer`、`latent action model`、`dynamics model` 三个关键词；不要求通读全部实验。

## 3. 先建立直觉

普通有标签数据是：

```text
当前帧 o_t + 真实动作 a_t -> 下一帧 o_(t+1)
```

无动作视频只有：

```text
当前帧 o_t -> 下一帧 o_(t+1)
```

Genie 的想法是：如果两帧之间发生了可重复的变化，可以让模型自己发明一个离散编号来概括这种变化：

```text
(o_t, o_(t+1)) -> latent action code z_t
```

这个编号的含义不是人工规定的“左、右、跳”，而是训练后从帧变化中涌现出来的。

## 4. Genie 三模块数据流

```text
原始视频帧
-> Spatiotemporal Video Tokenizer
-> 离散视频 tokens

相邻帧或相邻 token 状态
-> Latent Action Model
-> 离散 latent action z_t

历史视频 tokens + latent actions
-> Autoregressive Dynamics Model
-> 下一时刻视频 tokens
-> Video Decoder
-> 下一帧
```

三者分工：

| 模块 | 作用 | 不负责什么 |
|---|---|---|
| Video Tokenizer | 把像素视频压成离散时空 tokens | 不直接决定动作 |
| Latent Action Model | 从相邻状态变化中提取离散控制因素 | 不保证对应真实控制器 |
| Dynamics Model | 根据历史状态和 latent action 预测未来 | 不自动选择最优动作 |

## 5. VQ 离散化公式：逐步理解

设编码器先从相邻帧得到连续向量：

\[
h_t=E(o_t,o_{t+1})
\]

第 1 步：`E` 比较前后两帧，把变化压成向量 `h_t`。

设 codebook 中有 `K` 个可学习向量：

\[
\mathcal{C}=\{e_1,e_2,\ldots,e_K\}
\]

第 2 步：计算 `h_t` 到每个 codebook 向量的距离。

\[
d_k=\|h_t-e_k\|_2^2
\]

第 3 步：选择距离最近的编号：

\[
z_t=\arg\min_{k\in\{1,\ldots,K\}}d_k
\]

第 4 步：Dynamics Model 使用对应向量 `e_(z_t)` 预测未来：

\[
\hat{o}_{t+1}=D(o_{\le t},e_{z_t})
\]

直觉是：许多相似的帧间变化会被聚到同一个 code，逐渐形成有限的“动作词表”。

## 6. 训练与交互时的信息方向

训练时可以观察前后帧，因此能够反推 latent action：

```text
(o_t,o_(t+1)) -> z_t
```

交互生成时，未来帧还不存在，由用户或 agent 选择 `z_t`：

```text
(o_<=t,z_t) -> 预测 o_(t+1)
```

这是容易混淆的关键：训练时是“看结果推潜在原因”，交互时是“给潜在动作生成结果”。

## 7. 2 小时安排

### 0-25 分钟：读摘要与架构图

写出 Genie 的三个模块及各自输入输出。

### 25-55 分钟：理解 latent action

用“角色向左走、向右走、跳起”构造三个帧间变化例子，说明 code 的语义不是预先命名的。

### 55-85 分钟：手推 VQ

给定：

```text
h = [1.2, 0.9]
e1 = [1.0, 1.0]
e2 = [-1.0, 0.0]
e3 = [0.0, 2.0]
```

请分别计算三个平方距离，并写出 `z` 选择哪个 code。

### 85-110 分钟：连接 WAM

回答：Genie 为什么是 action-controllable world model，但还不是可直接部署到机器人的 WAM？

### 110-120 分钟：历史复习

不看笔记写出：Transformer 与 Scheduler 的职责区别；streaming 与 closed loop 的区别。

## 8. 今日输出物

### 8.1 Genie 数据流图

```text
相邻帧
->
-> 离散 latent action
->
-> 下一帧
```

### 8.2 VQ 手算

```text
d1 =
d2 =
d3 =
最终 code =
```

### 8.3 100 字总结

```text
Genie 能从无动作标签视频学习可控 latent action，是因为：
```

## 9. 今日自测

1. Video Tokenizer 与 Latent Action Model 的输出有何不同？
2. 为什么 `z_t` 是离散编号，但其 codebook embedding 是连续向量？
3. 训练和交互时，`z_t` 的获得方式有何不同？
4. latent action 可控为什么不等于真实机器人可执行？
5. Dynamics Model 与 Policy 的职责有什么区别？

## 10. 过关标准

- 能画出三个模块的数据流。
- 能逐步解释最近邻量化公式并完成手算。
- 能区分训练时反推动作与推理时选择动作。
- 能说明 Genie 与机器人 WAM 之间仍存在的动作对齐缺口。

