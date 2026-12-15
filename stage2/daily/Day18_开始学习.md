# Day 18：LAPA，把 Latent Action 接到机器人 VLA

> 今日目标：理解 LAPA 的三阶段训练，以及“用少量真实动作数据对齐”究竟发生在哪里。

## 1. 今天要回答的问题

```text
LAPA 为什么能使用无动作标签的人类或机器人视频？
Latent Action Quantization、Latent Pretraining、Action Fine-tuning 各做什么？
真实动作对齐是查表、单独映射器，还是模型微调？
为什么 latent action 可能改善跨机器人 embodiment 迁移？
```

## 2. 今日资料

- LAPA 论文：https://arxiv.org/abs/2410.11758
- LAPA HTML 版：https://arxiv.org/html/2410.11758
- LAPA 项目页：https://latentactionpretraining.github.io/
- LAPA 代码：https://github.com/LatentActionPretraining/LAPA
- 中文精读：https://zhuanlan.zhihu.com/p/6982550143

优先阅读项目页的 `Overview of LAPA` 与 `Analyzing Latent Actions`，再看论文方法图。

## 3. LAPA 三阶段主线

### 阶段 1：Latent Action Quantization

```text
(o_t,o_(t+1))
-> encoder
-> 连续变化表示
-> VQ codebook
-> 离散 latent action z_t
-> decoder 重建 o_(t+1)
```

目标：从无动作标签视频中得到伪动作标签 `z_t`。

### 阶段 2：Latent Pretraining

```text
当前观察 o_t + 语言指令 l
-> VLM / latent VLA
-> 预测 z_t
```

目标：让模型学会“在这个观察和任务下，应该产生哪类状态变化”。注意输入中不再需要未来帧；未来帧只在阶段 1 提取训练标签时使用。

### 阶段 3：Action Fine-tuning

```text
少量 (o_t,l,a_t) 真实机器人数据
-> 微调动作输出
-> 真实可执行动作 a_t
```

目标：把预训练获得的视觉、语言和变化先验迁移到具体机器人的动作空间。

## 4. 三个损失：逐步理解

### 4.1 状态变化量化

先编码并量化：

\[
h_t=E(o_t,o_{t+1}),\qquad z_t=\arg\min_k\|h_t-e_k\|_2^2
\]

再根据当前帧和 code 重建下一帧：

\[
\hat{o}_{t+1}=D(o_t,e_{z_t})
\]

重建误差的直觉形式：

\[
\mathcal{L}_{recon}=\|o_{t+1}-\hat{o}_{t+1}\|_1
\]

步骤：真实下一帧减预测下一帧，逐像素取绝对值并求和或平均；误差越小，说明该 code 越能解释状态变化。

### 4.2 Latent action 预测

把阶段 1 的 `z_t` 当作离散监督标签：

\[
\mathcal{L}_{latent}=-\log p_\theta(z_t\mid o_t,l)
\]

步骤：

1. 模型根据观察和指令输出每个 code 的概率。
2. 取真实伪标签 `z_t` 对应的概率。
3. 取负对数；概率越高，loss 越小。

### 4.3 真实动作微调

以连续动作为例：

\[
\mathcal{L}_{action}=\|a_t-\hat a_t\|_2^2
\]

步骤：逐维计算真实动作与预测动作之差，平方后求和或平均，再反向传播更新模型。

实际系统也可能使用离散 action token 的交叉熵或其他 action head 损失；关键是监督信号已经换成真实机器人动作。

## 5. “对齐”不要理解成固定查表

概念上可以写：

\[
g(z_t,o_t)\rightarrow a_t
\]

但 LAPA 的训练不必等价于学习一张固定的 `z -> a` 查找表。真实动作通常还取决于当前状态、机器人 embodiment、坐标系和任务；实践中是用少量 action-labeled trajectories 微调整个 VLA 或动作相关模块，使已有 latent-action 先验转化为真实动作预测能力。

## 6. 为什么有助于跨 Embodiment

不同机器人可能用不同关节数和动作坐标，但“靠近物体”“闭合夹爪”“把物体向左移动”等视觉状态变化可以共享。Latent action 先学习这种较抽象的变化，再用少量数据适配具体控制接口，因此可能减少直接绑定某一种机器人动作空间造成的过拟合。

这只是有利归纳偏置，不保证自动解决 embodiment gap。

## 7. 2 小时安排

### 0-25 分钟：读项目页 Overview

画出三阶段流程，并标明每阶段是否需要真实动作标签。

### 25-55 分钟：逐式理解三个损失

为每个公式写出输入、监督目标、更新对象。

### 55-80 分钟：分析“对齐”

解释为什么 `z -> a` 不能只做固定查表，至少写出状态、机器人结构、坐标系三个原因。

### 80-105 分钟：Genie 与 LAPA 初步对比

回答：Genie 主要追求可交互环境，LAPA 主要追求什么？

### 105-120 分钟：历史复习

默写 Policy、WAM、Planner 的职责；复述 `from_pretrained()` 做了什么。

## 8. 今日输出物

### 8.1 三阶段图

```text
阶段 1：
阶段 2：
阶段 3：
```

### 8.2 数据标签表

| 阶段 | 输入 | 监督目标 | 是否需要真实动作标签 |
|---|---|---|---|
| Action Quantization |  |  |  |
| Latent Pretraining |  |  |  |
| Action Fine-tuning |  |  |  |

### 8.3 100 字回答

```text
LAPA 中 latent action 与真实机器人动作之间靠什么对齐：
```

## 9. 今日自测

1. 阶段 1 为什么需要下一帧，阶段 2 推理时为什么不需要？
2. `L_latent` 中的标签来自哪里？
3. 少量真实动作数据主要在哪个阶段使用？
4. 为什么固定 `z -> a` 查表通常不够？
5. LAPA 与普通有动作标签 VLA 预训练的主要区别是什么？

## 10. 过关标准

- 能独立画出 LAPA 三阶段。
- 能逐步解释三个损失的输入和目标。
- 能准确说明真实动作对齐不是自动发生的。
- 能解释 latent action 对跨 embodiment 迁移的潜在价值与边界。

