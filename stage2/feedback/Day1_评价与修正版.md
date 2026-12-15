# Day 1 评价与修正版：Stage 2 全局预习

## 1. 总体评价

完成度：合格，适合进入 Day 2。

你今天最好的地方是：没有在不理解 baseline 的时候强行选择。这说明你知道“听过名字”和“形成判断”之间有距离。第二阶段论文和路线很多，能承认暂时不懂，本身就是正确的学习姿态。

但今天也暴露了两个核心空缺：

- WAM 和普通 world model 的区别还没建立。
- VLA 和 WAM 的关系说得太粗，不能只说“VLA 是 WAM 的前导”。

这两个问题会贯穿第二阶段，建议你今天先把下面几句背下来。

## 2. 你已经抓住的部分

### 2.1 Transformer 是基础

你的原句：

```text
transformer 是 vla wam 的主要架构，是基础
```

评价：

方向对。更准确地说：

```text
Transformer 是很多 VLA / WAM 模型的 backbone，因为它擅长把图像 token、语言 token、动作 token、时间 token 放进同一个序列或条件建模框架里。
```

注意：不是所有 WAM 都必须是 Transformer，但现在主流路线大量借用了 Transformer 的 scaling 能力。

### 2.2 视频生成和 WAM 的关系

你的原句：

```text
WAM 和视频生成都要求生成预测对未来的环境状态
```

评价：

这句话是对的，而且是 Day 1 里最接近主线的一句。

可以升级成：

```text
视频生成模型学习“未来会长什么样”，WAM 进一步要求模型理解“我执行某个动作后，未来会怎样变化”，并能把这种预测转化为可执行策略。
```

### 2.3 latent action 的作用

你的原句：

```text
latent action 是从帧间反推动作，是基础
```

评价：

抓到重点了。更完整版本：

```text
latent action 是从连续视频帧之间的变化中反推出的隐含动作表示。它的价值是：即使视频没有真实动作标签，模型也可能从状态变化里学到“是什么动作导致了变化”。
```

## 3. 需要修正的地方

### 3.1 WAM 和普通 world model 的区别

你写的是：

```text
不清楚
```

这是今天最应该补上的地方。

先给一个直觉版：

```text
普通 world model 更像“预测世界会怎么发展”；
WAM 更像“预测我的动作会怎样改变世界，并据此产生动作”。
```

更适合背诵的版本：

```text
World Model 关注状态转移：给定当前状态，预测未来状态。
World Action Model 关注动作条件下的状态转移和动作生成：给定当前状态、目标或语言指令，模型既要预测动作后的未来，也要支持输出可执行动作。
```

对比表：

| 对比项 | 普通 World Model | World Action Model |
|---|---|---|
| 核心问题 | 世界会怎么变 | 我做某个动作后世界会怎么变 |
| 输入 | 状态、历史观测 | 状态、历史观测、语言目标、动作或动作候选 |
| 输出 | 未来状态 / 视频 / latent | 未来状态 + 动作 / policy / value |
| 是否强调控制 | 不一定 | 强调 |
| 和机器人关系 | 可做模拟器或预测器 | 更接近 policy / planner |

### 3.2 VLA 和 WAM 的关系

你写的是：

```text
vla 是 wam 的前导
```

这句话容易误导。更准确：

```text
VLA 是从视觉和语言直接生成动作的 policy 模型；WAM 是让模型同时拥有世界预测和动作生成能力的路线。二者不是简单前后关系，而是可以结合：WAM 可以增强 VLA 的规划、评估和动作生成。
```

简单说：

```text
VLA 更偏“看见 + 听懂 + 做动作”。
WAM 更偏“看见 + 听懂 + 想象动作后果 + 做动作”。
```

## 4. 你的 10 句话修正版

可以把下面这版作为 Day 1 背诵稿：

```text
1. 第二阶段的主线是：从 Transformer 训练工程出发，理解视频生成，再通过 latent action 走向 WAM 和 baseline 复现。
2. Transformer 基础重要，因为很多 VLA / WAM 会把视觉、语言、动作和时间信息都变成 token 或条件表示来建模。
3. 视频生成重要，因为它提供了预测未来视觉状态的能力，这是 world model 的基础。
4. latent action 重要，因为它尝试从没有动作标签的视频中反推出可控动作表示。
5. WAM 和普通 world model 的区别是：WAM 不只预测世界变化，还关心动作如何改变世界，并支持生成可执行动作。
6. WAM 和 VLA 的关系是：VLA 负责从视觉语言到动作，WAM 可以给 VLA 加上未来预测、规划和动作后果评估能力。
7. π 系列值得看，因为它集中体现了 VLA 的动作表征、动作生成 head 和机器人泛化路线。
8. 我现在还不能选择 baseline，但可以先把 OpenVLA / iVideoGPT / Vid2World 作为易跑候选，把 Cosmos Policy / DreamZero 作为 WAM 主线候选。
9. 我最担心的困难是：Transformer 训练细节、视频生成代码结构、WAM 论文路线太多。
10. 明天我要先补：Transformer block 的整体结构，尤其是 attention、residual、layer norm 和 MLP 的作用。
```

## 5. Day 1 过关判断

你可以进入 Day 2。理由：

- 你知道第二阶段不是零散读论文，而是走向 WAM 和 baseline。
- 你已经抓住“视频生成 -> 未来状态预测 -> 动作控制”的方向。
- 你没有盲目选 baseline。

但 Day 2 之前请先背熟这三句：

```text
1. 视频生成模型预测未来长什么样，WAM 预测动作会怎样改变未来。
2. VLA 是看图听指令后直接做动作，WAM 是在动作前后加入世界预测和动作后果建模。
3. latent action 是从帧间变化中学出来的隐含动作，它让无动作标签视频也可能用于控制学习。
```

## 6. 我给你的建议

第二阶段前 8 天不要急着跑代码。你的 Transformer 基础还在补，先把下面这条线打牢：

```text
token -> embedding -> attention -> transformer block -> loss -> optimizer -> distributed training
```

之后看视频生成和 WAM，就不会被一堆模型名绕晕。
