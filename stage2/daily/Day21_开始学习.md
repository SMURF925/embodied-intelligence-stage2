# Day 21：WAM 综述 2——技术路线与分类坐标

> 今日目标：建立一张不会互相打架的 WAM 分类图，分清架构耦合、生成方式、状态表示和系统角色四个坐标轴。

## 1. 今天要回答的问题

```text
Cascaded 和 Joint 在比较什么？
AR 和 Diffusion 在比较什么？
Action-Conditioned Simulator 为什么不一定是 Policy？
World-Model-Augmented VLA 为什么可能不显式生成视频？
一篇论文为什么可以同时属于多个标签？
```

## 2. 今日资料

- Robot World Model Survey：https://ntumars.github.io/wm-robot-survey/
- WAM 综述：https://arxiv.org/abs/2605.12090
- Awesome-WAM：https://github.com/OpenMOSS/Awesome-WAM
- WAM 路线梳理：https://song2yu.github.io/world-model-vla/world-action-model.html

阅读顺序：先看 Robot World Model Survey 的三部分总图，再看 Awesome-WAM 的 Cascaded / Joint taxonomy，最后用路线梳理页补代表模型。

## 3. 四个分类坐标轴

### 3.1 模块耦合：Cascaded / Joint

```text
Cascaded：先预测未来或子目标，再由另一个模块生成动作。
Joint：未来状态与动作在共享或强耦合模型中联合学习。
```

### 3.2 生成方式：Autoregressive / Diffusion or Flow

```text
AR：按 token 或时间顺序逐步生成。
Diffusion / Flow：从噪声或简单分布迭代得到连续变量。
```

### 3.3 状态表示：Pixel / Token / Latent / Feature / Geometry

模型不一定真的输出可观看 RGB 视频。未来可以表示为：

- 像素或视频 latent；
- 离散图像 tokens；
- VLM hidden states；
- 3D flow、点云或轨迹；
- 任务相关 predictive features。

### 3.4 系统角色：Policy / Simulator / Augmentation

```text
Policy：直接产生可执行动作。
Simulator：给定动作，滚动预测环境未来。
Augmentation：为现有 Policy 提供辅助监督、规划、评估或 RL 训练环境。
```

## 4. 实用的四路线版图

这四条路线适合学习和 baseline 决策，但不是四个完全互斥的集合。

### A. Cascaded WAM / Predict-then-Act

```text
观察 + 任务
-> 未来视频 / 子目标
-> inverse dynamics / goal-conditioned policy
-> 动作
```

代表思路：UniPi、VLP、VideoPolicy、视觉子目标路线。

### B. Joint Video-Action Diffusion

```text
观察 + 任务 + 噪声未来/动作
-> 共享或耦合 denoiser
-> 未来状态 + 连续动作 chunk
```

代表思路：PAD、UWM、VideoVLA、Cosmos Policy、DreamZero。

### C. Autoregressive Action World Model

```text
图像 tokens + 语言 tokens + 状态 tokens + 动作 tokens
-> 自回归 Transformer
-> 未来图像/状态 + 动作
```

代表思路：GR-1、GR-2、WorldVLA。

### D. World-Model-Augmented VLA / Planner

```text
低延迟 Policy 负责动作
+ World Model 提供 imagined rollout、评价、辅助损失或 RL 环境
```

它不要求部署时每一步都生成完整视频。World Model 可以只在训练、规划或候选动作评分时使用。

## 5. 为什么分类会重叠

例子：一个系统可以是：

```text
Joint：未来与动作共同训练
+ Diffusion：通过去噪生成
+ Latent：未来在视频 latent 中表示
+ Policy：最终直接输出动作
```

因此不要问“它到底是 Joint 还是 Diffusion”，因为两个标签回答不同问题。

可以把一篇论文写成四元组：

\[
M=(C,G,R,U)
\]

其中：

- `C`：Coupling，Cascaded 或 Joint；
- `G`：Generation，AR、Diffusion 或 Flow；
- `R`：Representation，Pixel、Latent、Feature 或 Geometry；
- `U`：Usage，Policy、Simulator 或 Augmentation。

## 6. 2 小时安排

### 0-30 分钟：读两张总图

分别记录 Robot World Model Survey 和 Awesome-WAM 用了什么分类原则。

### 30-60 分钟：画四坐标轴

每个轴写定义、两个选项和一个判断问题。

### 60-90 分钟：放置代表模型

把 Genie、LAPA、GR-2、π0、DreamZero 暂时放入版图；不确定的格子允许写问号并说明原因。

### 90-110 分钟：做重叠判断

判断以下标签是否冲突：`Joint + Diffusion`、`Cascaded + AR`、`Simulator + Latent`、`Augmented VLA + 不生成 RGB`。

### 110-120 分钟：历史复习

闭卷解释：两个输出 head 为什么不自动等于 WAM？

## 7. 今日输出物

### 7.1 WAM 总版图

| 路线 | 耦合方式 | 生成方式 | 未来表示 | 系统角色 | 代表工作 |
|---|---|---|---|---|---|
| Cascaded |  |  |  |  |  |
| Joint Diffusion |  |  |  |  |  |
| AR Action WM |  |  |  |  |  |
| WM-Augmented VLA |  |  |  |  |  |

### 7.2 五篇论文四元组

```text
Genie =
LAPA =
GR-2 =
π0 =
DreamZero =
```

## 8. 今日自测

1. Cascaded/Joint 与 AR/Diffusion 为什么不能放在同一个二选一问题里？
2. Joint WAM 是否一定输出像素视频？
3. Simulator 怎样变成 Planner 的工具？
4. World-Model-Augmented VLA 与 Joint WAM 的主要结构区别是什么？
5. 用四元组描述一篇你熟悉的模型。

## 9. 过关标准

- 能说清四个分类轴。
- 能画出四条实用路线并知道它们会重叠。
- 能用 `(Coupling, Generation, Representation, Usage)` 描述论文。
- 不再把 AR、Joint、Simulator 当成互斥类别。

