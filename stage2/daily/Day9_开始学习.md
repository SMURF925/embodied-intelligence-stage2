# Day 9：视频生成总路线

> 今日目标：从第一阶段的扩散模型知识，过渡到第二阶段的视频生成路线。今天重点不是精读每篇论文，而是建立 DDPM -> DiT -> Sora -> CogVideoX/Open-Sora -> CausVid/Self-Forcing 的发展图。

## 1. 今天要回答的问题

```text
视频生成相比图像生成多了什么难点？
DiT 为什么能替代 U-Net 成为重要路线？
Sora / CogVideoX / Open-Sora / CausVid / Self-Forcing 分别在解决什么问题？
视频生成和 WAM 的连接点在哪里？
```

## 2. 今日资料

- Sora 技术报告解读：https://zhuanlan.zhihu.com/p/706722494
- CogVideoX：https://github.com/THUDM/CogVideo
- CogVideoX 论文：https://arxiv.org/abs/2408.06072
- Open-Sora：https://github.com/hpcaitech/Open-Sora
- Open-Sora 代码解读：https://zhuanlan.zhihu.com/p/681630040
- CausVid：https://github.com/tianweiy/CausVid
- CausVid 论文：https://arxiv.org/abs/2412.07772
- Self-Forcing：https://github.com/guandeh17/Self-Forcing

今天可以只扫读，不要求全部精读。

## 3. 2 小时安排

### 0-25 分钟：图像生成到视频生成

图像生成：

```text
生成一个空间结构：H x W
```

视频生成：

```text
生成一个时空结构：T x H x W
```

视频多出的难点：

- 时间一致性。
- 运动合理性。
- 镜头和物体状态连续。
- 计算量更大。
- 长视频误差累积。

### 25-50 分钟：DDPM -> DiT

第一阶段你已经学过：

```text
DDPM：从噪声逐步去噪生成样本。
DiT：用 Transformer 替代 U-Net 做扩散模型 backbone。
```

DiT 的意义：

```text
把图像或视频 latent 切成 patch token，再用 Transformer 建模。
```

这为视频和 WAM 铺路，因为：

```text
视频、语言、动作都可以变成 token 或条件输入。
```

### 50-85 分钟：视频生成路线

路线图：

```text
DDPM
-> DiT
-> Sora：scaling + spacetime patch
-> CogVideoX：开源工程化视频生成
-> Open-Sora：开源复现 Sora 范式
-> CausVid / Self-Forcing：因果流式与暴露偏差
```

每个关键词：

| 名称 | 直觉 | 重点 |
|---|---|---|
| DDPM | 逐步去噪 | 生成基本范式 |
| DiT | Transformer 做扩散 backbone | token 化和 scaling |
| Sora | 时空 patch + 大规模视频生成 | 世界模拟直觉 |
| CogVideoX | 开源视频生成工程路线 | 3D VAE、MMDiT |
| Open-Sora | 开源 Sora-like 框架 | 代码结构可读 |
| CausVid | 因果视频生成 | 更接近在线预测 |
| Self-Forcing | 缓解暴露偏差 | 生成时减少训练推理不一致 |

### 85-110 分钟：视频生成到 WAM

普通视频生成：

```text
给文本 prompt，生成未来视频。
```

WAM 需要：

```text
给当前观测、目标和动作条件，预测动作后的未来，并支持动作选择。
```

所以缺口是：

- 动作条件。
- 因果流式预测。
- 可交互闭环。
- 与真实 robot action 对齐。
- policy / planner 接口。

### 110-120 分钟：今日收束

写一句主线：

```text
视频生成提供未来视觉预测能力，但 WAM 还需要动作条件和闭环控制能力。
```

## 4. 今日输出物

### 4.1 路线表

| 阶段 | 解决的问题 | 留下的问题 |
|---|---|---|
| DDPM |  |  |
| DiT |  |  |
| Sora |  |  |
| CogVideoX / Open-Sora |  |  |
| CausVid / Self-Forcing |  |  |

### 4.2 视频生成到 WAM 的缺口

```text
普通视频生成要变成 WAM，还缺：
1. 
2. 
3. 
4. 
```

### 4.3 今日 5 句话

```text
1. 视频生成比图像生成多了：
2. DiT 的意义是：
3. Sora 的关键直觉是：
4. CausVid / Self-Forcing 重要，因为：
5. 视频生成和 WAM 的连接点是：
```

## 5. 今日自测

1. 视频生成相比图像生成多了哪个维度？
2. DiT 为什么适合扩展到视频？
3. Sora 的 spacetime patch 直觉是什么？
4. 为什么因果流式视频生成对机器人重要？
5. 普通视频生成距离 WAM 还缺哪些能力？

## 6. 过关标准

- 能画出视频生成发展路线。
- 能解释视频生成的时间一致性难点。
- 能说出 DiT 和 spacetime patch 的意义。
- 能把视频生成和 WAM 的差距讲清楚。
