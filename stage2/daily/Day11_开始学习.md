# Day 11：Sora / Cosmos 技术报告思想

> 今日目标：理解大规模视频生成为什么被看作 world simulator 的雏形，以及 Cosmos 这类 World Foundation Model 为什么对 Physical AI 重要。

## 1. 今天要回答的问题

```text
Sora 的核心范式是什么？
为什么 spacetime patch + scaling 会让视频模型更像世界模型？
Cosmos 为什么叫 World Foundation Model？
视频生成模型距离机器人可用世界模型还缺什么？
```

## 2. 今日资料

- Sora 技术报告解读：https://zhuanlan.zhihu.com/p/706722494
- Sora 技术报告：https://openai.com/index/video-generation-models-as-world-simulators/
- Cosmos：https://arxiv.org/abs/2501.03575
- Cosmos 代码：https://github.com/NVIDIA/Cosmos

## 3. 2 小时安排

### 0-30 分钟：复习 Sora 的主线

先用一句话记：

```text
Sora 的关键不是单个技巧，而是把视频压缩成统一的 spacetime patches，再用大规模 diffusion transformer 做生成。
```

请重点看：

- 视频先压缩到 latent。
- latent 被切成 spacetime patches。
- Transformer 在这些时空 token 上学习生成。
- scaling 后模型开始表现出一定的世界模拟能力。

### 30-60 分钟：World Simulator 的直觉

普通视频生成：

```text
文本 prompt -> 视频
```

world simulator 直觉：

```text
当前状态 / 条件 -> 未来可能如何演化
```

视频模型像 world simulator，是因为它必须学习：

- 物体如何保持一致。
- 运动如何连续。
- 接触、遮挡、重力等物理线索。
- 场景如何随时间变化。

但注意：

```text
像 world simulator 不等于已经是机器人可用的 WAM。
```

### 60-90 分钟：Cosmos 的 Physical AI 定位

Cosmos 的定位可以先这样理解：

```text
为 Physical AI 提供 world foundation model，让机器人、自动驾驶等系统拥有可复用的世界预测和仿真能力。
```

你今天重点看三件事：

1. 它关注真实物理世界的视频和状态变化。
2. 它试图提供可复用的 world model 能力。
3. 它可以为下游控制、规划、数据生成或评估服务。

### 90-115 分钟：视频模型变成 WAM 还缺什么

至少缺：

- 动作条件：模型知道哪个动作导致哪个变化。
- 动作空间对齐：动作能对应机器人可执行控制量。
- 因果流式：不能依赖未来帧。
- 规划接口：能比较候选动作后果。
- 闭环更新：真实观测回来后能修正预测。

### 115-120 分钟：今日收束

写一句：

```text
Sora/Cosmos 给了视频世界预测能力，但 WAM 还需要动作接口和闭环控制接口。
```

## 4. 今日输出物

### 4.1 Sora 主线

```text
视频
-> 
-> 
-> 
-> 生成视频
```

### 4.2 Cosmos 定位

```text
Cosmos 对 Physical AI 的意义是：
```

### 4.3 视频模型变成 WAM 还缺 5 件事

```text
1. 
2. 
3. 
4. 
5. 
```

## 5. 今日自测

1. spacetime patch 的直觉是什么？
2. 为什么大规模视频模型可能学到一些世界规律？
3. Cosmos 为什么和 Physical AI 有关？
4. world simulator 和 WAM 有什么差别？
5. 视频模型要服务机器人控制，还需要哪些接口？

## 6. 过关标准

- 能说清 Sora 的 scaling + spacetime patch 范式。
- 能解释 Cosmos 的 world foundation model 定位。
- 能列出视频生成到 WAM 的关键缺口。
