# Day 11：Sora / Cosmos 技术报告思想学习笔记

> 完成日期：2026-09-21  
> 主题：Sora 的规模化视频生成范式、World Simulator、Cosmos World Foundation Model 与机器人 WAM

## 1. 今天的目标

- 复述 Sora 从视频到 spacetime patches 再到 Diffusion Transformer 的完整链路。
- 理解大规模视频模型为什么会表现出部分世界模拟能力。
- 理解 Cosmos 的 World Foundation Model 定位及其与 Physical AI 的关系。
- 区分视频生成、world simulator、action-conditioned WAM 和完整机器人控制系统。

## 2. Sora 的核心范式

```text
原始图片或视频
→ 时空压缩网络
→ latent
→ spacetime patches
→ Diffusion Transformer
→ 生成的视频 latent
→ Decoder
→ 像素视频
```

Spacetime patches 统一的是每个视觉 token 的表示接口，并不要求所有输入拥有相同 token 数。图片可以看作 `T=1` 的视频；时长、分辨率和宽高比不同的数据可以产生不同长度、不同网格形状的 patch 序列。

这里的 scaling 是模型容量、训练数据和训练计算量的共同扩大。Sora 技术报告观察到随着训练规模增加，模型会表现出一定的三维一致性、物体持久性和状态变化能力。

参考：[Sora 官方技术报告](https://openai.com/index/video-generation-models-as-world-simulators/)。

## 3. World Simulator 的直觉与边界

普通文本生成视频主要回答：

```text
给定文本，生成一段看起来合理的视频。
```

World simulator 更关注：

```text
给定当前状态和条件，未来可能怎样演化。
p(s_(t+1) | s_t, condition)
```

同一个当前状态可能存在多个合理未来，因此它通常是一个条件概率问题。对于机器人，最关键的条件之一是动作：

```text
p(o_(t+1) | o_t, a_t)
```

视频模型为了预测连续画面，可能从大规模数据中学习运动、遮挡、物体持续存在、接触和状态变化等统计规律。但“生成看起来真实”不等于“模拟因果正确”：模型仍可能让杯子穿过桌面、无接触移动或凭空出现物体。

所以更准确的结论是：Sora 展示了 world simulator 的部分能力和有希望的 scaling 路线，但不是可靠物理定律模拟器，也不是机器人可直接使用的 WAM。

## 4. Cosmos 的 World Foundation Model 定位

```text
World：建模物理世界及其变化
Foundation：大规模预训练后可复用、可后训练、可适配不同下游场景
Model：学习世界表示和演化规律
```

Foundation 的关键不只是模型大，而是它提供通用起点，可以适配机器人、自动驾驶和智能基础设施等多种 Physical AI 场景。

Cosmos 论文将 Physical AI 所需能力直观地分成两个数字孪生：

```text
Policy model：智能体自身的数字孪生，负责提出或生成动作。
World model：外部世界的数字孪生，负责预测世界和动作后果。
```

Cosmos 平台包括数据整理流程、视频 tokenizer、预训练 world foundation models 和后训练示例，可为下游提供：

- 生成或扩充训练数据；
- 预测未来状态；
- 模拟并评估候选行为；
- 帮助训练、测试或验证 policy；
- 通过后训练适配具体机器人或自动驾驶场景。

参考：[Cosmos 论文](https://arxiv.org/abs/2501.03575)、[Cosmos 官方仓库](https://github.com/NVIDIA/Cosmos)。

## 5. 视频模型到机器人 WAM 的五项缺口

1. **动作条件**：学习 `p(o_(t+1)|o_t,a_t)`，区分不同动作的未来。
2. **动作空间对齐**：动作必须对应关节、末端位姿、夹爪、速度或离散技能等真实控制量。
3. **因果低延迟流式推理**：只能使用过去和现在，并在控制周期内及时返回结果。
4. **规划与评估接口**：将预测未来转化成风险、奖励、任务进展或价值，以比较候选动作。
5. **真实闭环更新**：执行后读取新观察，修正预测并重新规划。

角色分工：

```text
Policy：根据观察和目标提出动作或候选动作。
WAM：预测每个候选动作会造成什么未来。
Planner：搜索、比较预测结果并选择动作。
```

实际系统可以把多个功能集成到同一模型中，但概念职责仍需区分。

## 6. 四个层次的区别

```text
普通视频生成：根据提示生成视觉上合理的视频。
World Simulator：根据当前状态和条件预测世界可能如何演化。
Action-Conditioned WAM：预测指定动作会造成什么未来。
完整机器人控制系统：WAM + Policy/Planner + 可执行动作接口 + 真实闭环。
```

## 7. 今日自测修正版

1. Sora 将图片或视频压缩到 latent，切成 spacetime patches，使用 Diffusion Transformer 生成 latent，再经 decoder 返回像素视频；统一的是 token 表示格式，而非固定序列长度。
2. 大规模视频训练迫使模型学习时间连续、遮挡、运动和物体状态变化等统计规律，但视频逼真与局部一致不证明模型掌握可靠物理定律。
3. Cosmos 是可通过后训练适配不同 Physical AI 场景的通用 world foundation model 平台，可用于数据生成、未来预测、候选行为评估和 policy 训练测试。
4. 普通视频生成重在画面；world simulator 重在状态演化；action-conditioned WAM 重在动作后果；完整控制系统还包含动作生成、规划、执行和真实闭环。
5. 视频模型进入机器人控制需动作条件、动作空间对齐、因果低延迟、规划评估和闭环更新；Policy 提动作，WAM 预测后果，Planner 比较并选择。

## 8. 今日 5 句话

1. Sora 先将视觉数据压缩成 latent，再切成统一接口的 spacetime patches，交给大规模 Diffusion Transformer 生成。
2. 大规模视频训练可能让模型表现出三维一致性和物体持久性，但这些统计规律不等于可靠的物理定律。
3. Cosmos 的 Foundation 强调大规模预训练后的通用、可复用和可适配能力，而不只是模型规模大。
4. Action-conditioned WAM 需要根据当前观察和指定动作预测未来，普通视频生成模型并不天然具备该能力。
5. 完整机器人控制还需要动作空间对齐、Policy/Planner 接口、因果低延迟推理和执行后的真实闭环纠错。

## 9. 需要复习的薄弱点

### 9.1 Foundation 不等于“大模型”

需要固定为：通用预训练基础 + 多下游复用 + 后训练或微调适配。

### 9.2 Policy、WAM、Planner 的角色

学习过程中曾说 WAM 负责生成决策动作。概念上应区分：Policy 提出动作，WAM 预测动作后果，Planner 搜索、比较并选择。

### 9.3 Loss Scaling 仍是跨日薄弱点

历史复习时再次将其说成防止 overflow。正确因果链：

```text
FP16 小梯度可能 underflow 为 0
→ 放大 loss 使 backward 梯度进入可表示范围
→ 更新前 unscale 恢复真实梯度
```

Scale 太大反而可能造成 overflow；动态 loss scaling 检测到 `inf/NaN` 后会跳过更新并降低 scale。

## 10. 过关判断

Day 11 基本过关。Sora 主线、World Simulator/WAM 层次、Cosmos 与 Physical AI 的关系已经建立；Foundation 的精确定义和三类模块的职责需要继续复习。学习者选择不再追加 Loss Scaling 复测，因此该项继续保留为历史薄弱点。
