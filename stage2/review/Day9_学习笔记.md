# Day 9：视频生成总路线学习笔记

> 完成日期：2026-09-21  
> 主题：DDPM → DiT → Sora / CogVideoX / Open-Sora → CausVid / Self-Forcing → WAM

## 1. 今天的目标

- 理解视频生成相比图像生成新增的时间维度与困难。
- 区分扩散生成范式 DDPM 和网络骨干 DiT。
- 建立主流视频生成路线的定位图。
- 理解因果流式生成、exposure bias，以及普通视频生成到 WAM 的能力缺口。

## 2. 视频生成比图像生成难在哪里

```text
图像：H × W
视频：T × H × W
```

增加 `T` 后，模型不但要让每一帧看起来真实，还必须让多帧共同构成合理过程。

- **时间一致性**：同一物体的身份、颜色、形状、位置变化和镜头状态要前后连续，不能无故闪烁或突变。
- **运动合理性**：速度、方向、轨迹和物体交互要自然。
- **物理合理性**：动作及其结果要符合接触、重力、碰撞和遮挡等真实规律。
- **长时误差累积**：前面生成的小错误会成为后续生成的条件并不断放大。
- **成本更高**：时间维使 token 数量增加，标准 Attention 的主要成本又随序列长度近似二次增长。

需要区分：时间一致性关注“前后是否连续”，物理合理性关注“变化是否符合世界规律”。

## 3. DDPM 与 DiT 的关系

```text
DDPM：描述如何加噪、学习去噪，并从噪声逐步生成样本。
DiT：使用 Transformer 充当扩散模型的去噪 backbone。
```

两者不互相替代。一个典型系统可以同时是扩散模型，又使用 DiT 作为网络架构。

DiT 的关键接口是：

```text
图像或视频 latent
→ patch / spacetime patch tokens
→ Transformer
→ 预测噪声、速度或其他扩散训练目标
```

[DiT 论文](https://arxiv.org/abs/2212.09748)

## 4. 视频生成发展路线

| 阶段 | 主要作用 | 仍需解决的问题 |
|---|---|---|
| DDPM | 建立逐步加噪和去噪的生成范式 | 原始结构主要面向图像，采样步骤较多 |
| DiT | 用 Transformer 建模 latent patch tokens，便于扩展和 scaling | 视频 token 数量大，时间结构仍需专门处理 |
| Sora | 将压缩后的视频表示为 spacetime patches，并用 diffusion transformer 生成 | 公开技术报告没有给出完整训练实现与全部细节 |
| CogVideoX | 使用 3D causal VAE 压缩时空，并通过专门的 Transformer 结构融合视频与文本 | 训练和推理成本仍高，长视频一致性仍困难 |
| Open-Sora | 提供开放的 Sora-like 研究与复现框架 | 它是独立的开放实现与探索，不是 OpenAI Sora 源代码 |
| CausVid | 将高质量双向扩散 teacher 蒸馏为快速因果、自回归 student | 长时生成仍可能积累误差 |
| Self-Forcing | 训练时使用模型自己的生成历史，缓解 exposure bias | 自生成轨迹仍可能退化，需要更强的长时稳定性 |

参考：[Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/)、[CogVideoX 论文](https://arxiv.org/abs/2408.06072)、[Open-Sora](https://github.com/hpcaitech/Open-Sora)、[CausVid 论文](https://arxiv.org/abs/2412.07772)、[Self-Forcing 论文](https://arxiv.org/abs/2506.08009)。

## 5. Spacetime Patch 的直觉

视频 latent 的形状通常写成：

```text
z：[C,T,H,W]
```

Spacetime patch 沿 `T、H、W` 把 latent 切成局部时空块。每个 token 表示一小段连续时间和一小块空间内的 latent 信息；`C` 是保留在 patch 内部的特征通道，不是通常意义上的切分轴。

这让 Transformer 可以用统一 token 接口处理视频，并进一步与文本、状态和动作条件结合。

## 6. CausVid 与 Self-Forcing

### 6.1 CausVid

```text
高质量、较慢、能双向观察视频的扩散 teacher
                    ↓ 蒸馏
快速、因果、自回归、适合流式生成的 student
```

它重点改善的是推理速度、因果生成和流式预测能力，使视频模型更接近在线机器人场景。

### 6.2 Self-Forcing 与 Exposure Bias

Exposure bias 的根因是：

```text
训练：条件是数据集里的真实历史
推理：条件是模型自己生成的历史
                 ↓
训练与推理的输入分布不一致
                 ↓
小错误进入后续上下文并不断累积
```

Self-Forcing 在训练时让模型也基于自己生成的历史继续预测，从而学习如何面对自身误差，而不是只在理想的真实历史上训练。

## 7. 普通视频生成到 WAM 的缺口

普通视频生成通常回答：

```text
给定文本，未来画面可能长什么样？
```

机器人 WAM 还需要：

1. **动作条件**：给定当前观察和动作，预测动作造成的未来。
2. **动作空间对齐**：能与机器人关节、末端执行器或离散动作接口对应，而不只是产生视觉变化。
3. **动作评估与规划**：比较多个候选动作的后果，并为 policy 或 planner 提供依据。
4. **因果低延迟推理**：不能偷看未来，并能跟上控制循环。
5. **真实闭环**：不断接收真实新观察，修正内部预测和后续动作。

空间理解是重要基础，但不能代替动作条件、规划接口和闭环纠错。

## 8. 今日自测修正版

1. 视频比图像多出时间维，必须同时解决时间一致性、运动与物理合理性、计算成本和长时误差累积。
2. DDPM 是扩散生成范式，DiT 是 Transformer 去噪 backbone；二者可以组合。Spacetime patch 是视频 latent 中覆盖局部时间与空间范围的 token。
3. Sora 展示了 latent spacetime patches 与 diffusion transformer 的大规模视频路线；CogVideoX 强调 3D causal VAE、文本视频融合和开放工程；Open-Sora 是可阅读、修改和复现的独立开放框架。
4. CausVid 用高质量双向 teacher 蒸馏快速因果 student；Self-Forcing 让训练也使用自生成历史，以缓解真实历史训练与自生成历史推理之间的 exposure bias。
5. WAM 至少需要动作条件、可执行动作接口、候选动作评估与规划、因果低延迟推理和真实闭环观察。

## 9. 今日 5 句话

1. 视频生成在空间之外增加了时间维，因此必须同时保证单帧质量、前后连续性和物理合理性。
2. DDPM 描述扩散生成过程，DiT 描述用于去噪的 Transformer backbone，两者可以同时出现在一个模型中。
3. Sora、CogVideoX 和 Open-Sora共同推动 latent spacetime token 的视频生成路线，但三者分别偏向规模化范式、开放工程模型和开放复现研究。
4. CausVid通过 teacher-student 蒸馏追求快速因果生成，Self-Forcing通过训练时使用自生成历史缓解 exposure bias。
5. 视频预测是 WAM 的基础，但机器人还需要动作条件、动作空间对齐、候选后果评估、低延迟因果推理和真实闭环。

## 10. 需要复习的薄弱点

### 10.1 Exposure bias 要记住根因，而不只是结果

不能只说“小错误不断累计”。完整因果链是：

```text
训练看真实历史、推理看自身历史
→ 输入分布不一致
→ 模型不熟悉自身错误状态
→ 错误持续累积
```

### 10.2 WAM 能力不能只概括成“理解空间并输出动作”

需要明确动作条件预测、可执行动作接口、候选动作评估、因果低延迟和真实闭环五个接口。

### 10.3 系统定位要避免混写

- Sora：规模化 latent video diffusion transformer 路线。
- CogVideoX：包含 3D causal VAE 和文本视频融合的开放视频生成模型。
- Open-Sora：独立开放复现与研究框架，不是 Sora 的官方开源版本。

## 11. 过关判断

Day 9 基本过关。视频难点、DDPM/DiT 区别和 CausVid 直觉已经掌握；经过复测后能够列出 WAM 的核心能力。后续开始新内容前，应先复述 exposure bias 的完整根因，而不只说误差累积。
