# Day 25：OpenVLA、GR-2 与四种动作表征

> 今日目标：比较普通离散 action token、FAST、flow matching 和 future-state/latent-frame 动作接口，并回答 WAM 应如何选择动作表征。

## 1. 今天要回答的问题

```text
OpenVLA 怎样把连续动作变成语言模型 token？
FAST 为什么比逐维 binning 更适合 action chunk？
Flow matching 为什么适合连续灵巧动作？
GR-2 怎样把视频预测先验接到动作预测？
WAM 是否存在唯一最佳动作表征？
```

## 2. 今日资料

- OpenVLA 项目页：https://openvla.github.io/
- OpenVLA 论文：https://arxiv.org/abs/2406.09246
- OpenVLA 代码：https://github.com/openvla/openvla
- GR-2 论文：https://arxiv.org/abs/2410.06158
- GR-2 项目页：https://gr2-manipulation.github.io/
- FAST：https://www.pi.website/research/fast
- π0：https://arxiv.org/abs/2410.24164

## 3. OpenVLA：逐维离散 Action Tokens

OpenVLA 的主线：

```text
image
-> DINOv2 + SigLIP visual encoder
-> projector
-> Llama 2 backbone
-> action tokens
-> continuous 7D action
```

对连续动作的每一维分别切成 256 个 bins。设某一维训练数据使用区间 `[a_min,a_max]`，bin 宽近似为：

\[
\Delta=\frac{a_{max}-a_{min}}{256}
\]

连续值量化为：

\[
k=\operatorname{clip}\left(\left\lfloor\frac{a-a_{min}}{\Delta}\right\rfloor,0,255\right)
\]

再把整数 `k` 映射成 LLM 词表中的 action token，用 next-token cross-entropy 训练。

优点：实现简单，可直接复用语言模型训练栈。

局限：每一维独立量化，忽略 action chunk 的时间相关性；bin 数固定时存在量化误差，高频灵巧动作需要更长 token 序列。

## 4. FAST：先压缩轨迹，再 Tokenize

```text
action chunk
-> normalize
-> DCT
-> quantize frequency coefficients
-> low-frequency-first flatten
-> BPE
-> compressed action tokens
```

### 4.1 DCT 直觉

平滑动作轨迹相邻时间步变化不大。DCT 将时间序列表示为不同频率的组合：

```text
低频：整体方向和缓慢变化
高频：快速抖动和细节
```

多数能量集中在少量低频系数，因此量化后会出现许多零或重复模式，适合 BPE 继续压缩。

### 4.2 与普通 Binning 的差别

```text
普通 binning：每个时间步、每个动作维度分别离散化。
FAST：先利用整段动作的时间结构压缩，再形成 tokens。
```

## 5. Flow Matching：直接生成连续 Action Chunk

复习 Day23：

\[
A^\tau=\tau A+(1-\tau)\epsilon
\]

模型学习速度场，把噪声动作逐步流向真实动作分布。

优点：

- 连续精度高；
- 适合多峰动作分布；
- 能整体生成 action chunk；
- 适合高频灵巧控制。

局限：推理需要多步积分，训练和部署结构比 AR token 更复杂。

## 6. GR-2：未来视频 + Action Trajectory

GR-2 先在大规模互联网视频上做 video generative pretraining，再使用机器人轨迹同时微调未来图像和动作预测：

```text
language + observation history + robot state history
-> GPT-style video model
├── VQGAN future image tokens -> future frames
└── conditional VAE action head -> continuous action trajectory
```

它的重要点不是把动作简单变成图像 token，而是让视频预测先验与连续 action trajectory 在机器人数据上共同训练。未来帧提供 dynamics 监督，action head 提供可执行控制接口。

能力边界：同时输出未来和动作不自动证明动作真正依赖未来预测，仍需消融实验检查 world-prediction supervision 是否改善控制，以及推理中两个分支如何耦合。

## 7. Future-State / Latent-Frame 作为动作接口

另一类路线不直接把低层控制当第一输出，而是先预测：

- future image / subgoal image；
- object flow / keypoint trajectory；
- future latent feature；
- affordance 或接触状态。

再由 inverse dynamics 或低层 controller 转成动作。

优点：容易利用视频数据和跨 embodiment 的视觉变化先验。

局限：未来状态不等于可执行动作；需要解决可达性、多解、坐标和实时控制。

## 8. 四种表征对比

| 表征 | 连续精度 | 训练范式 | 推理特点 | 适合场景 |
|---|---|---|---|---|
| 逐维离散 token | 中等/受 bin 限制 | AR cross-entropy | 简单但序列可能长 | 开源 VLA baseline |
| FAST token | 较高 | 压缩后 AR | token 更短，训练快 | AR 大规模动作学习 |
| Flow matching | 高 | 速度场 MSE | 多步积分 | 灵巧连续 action chunk |
| Future-state mediated | 取决于下游 controller | 视频/latent 预测 + 动作映射 | 多阶段 | 跨 embodiment、WAM/Cascaded |

## 9. WAM 应该选哪一种

没有脱离路线和硬件约束的唯一答案：

```text
想统一到 LLM/AR scaling：优先 FAST 或其他高效 action tokenizer。
重视高频连续灵巧控制：优先 flow matching / diffusion action head。
重视 world-action 显式耦合：未来状态表示 + 可执行 action head 的 hybrid。
重视低成本开源复现：先从 OpenVLA 离散 token baseline 开始。
重视跨 embodiment 视频迁移：future-state / latent-frame 表示有价值，但必须补动作对齐。
```

一个现实 WAM 往往是混合方案：未来状态用 video latent 或 tokens，真实动作仍由 flow、cVAE 或 action tokenizer 表示。

## 10. 2 小时安排

### 0-30 分钟：读 OpenVLA action token

手算一个动作维度的 bin index，并说明 1%-99% quantile 为什么比绝对 min/max 更抗离群值。

### 30-55 分钟：画 FAST Pipeline

解释 DCT 与 BPE 分别利用哪一种冗余。

### 55-80 分钟：比较 Flow

从训练目标、推理方式、连续精度和延迟比较 FAST 与 flow matching。

### 80-105 分钟：读 GR-2

画出视频预训练、机器人联合微调、未来图像 head 和 action head。

### 105-120 分钟：做路线选择

针对“单卡 baseline”和“高性能 Joint WAM”分别选择动作表示并说明理由。

## 11. 今日输出物

### 11.1 动作表征决策表

| 表征 | 精度 | 训练速度 | 推理延迟 | World coupling | 复现难度 |
|---|---:|---:|---:|---:|---:|
| OpenVLA binning |  |  |  |  |  |
| FAST |  |  |  |  |  |
| Flow matching |  |  |  |  |  |
| Future-state mediated |  |  |  |  |  |

### 11.2 两个选择

```text
单卡可复现 baseline，我选择：
原因：

面向高性能 WAM，我选择：
原因：
```

## 12. 今日自测

1. OpenVLA 的 256-bin 离散化会产生什么误差？
2. FAST 中 DCT 和 BPE 分别负责什么？
3. Flow matching 为什么适合连续 action chunk？
4. GR-2 的未来图像预测与动作预测各提供什么监督？
5. 为什么 future frame 不能直接当真实动作？
6. WAM 为什么常需要混合动作表示？

## 13. 过关标准

- 能逐步解释四种动作表征。
- 能手算简单 binning，并说明量化误差来源。
- 能画出 GR-2 的视频预训练与联合微调路线。
- 能根据 AR scaling、灵巧控制、world coupling 和复现成本选择表示。

