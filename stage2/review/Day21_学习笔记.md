# Day 21：WAM 综述 2——技术路线与分类坐标

> 完成日期：2026-10-28  
> 主题：用 Coupling、Generation、Representation、Usage 四个独立坐标描述 WAM

## 1. 今日目标

- 区分 Cascaded/Joint 与 AR/Diffusion 所回答的不同问题。
- 理解未来状态不一定表示为可观看 RGB 视频。
- 区分 Policy、Simulator 和 Augmentation 三种系统角色。
- 使用四元组描述论文，并理解不同路线标签可以重叠。

## 2. 四个分类坐标轴

一篇论文可以写成：

\[
M=(C,G,R,U)
\]

其中：

| 轴 | 全称 | 判断问题 | 常见标签 |
|---|---|---|---|
| \(C\) | Coupling | 状态预测和动作生成怎样连接？ | Cascaded / Joint |
| \(G\) | Generation | 输出通过什么过程产生？ | AR / Diffusion / Flow |
| \(R\) | Representation | 未来世界用什么形式表示？ | Pixel / Token / Latent / Feature / Geometry |
| \(U\) | Usage | 模型在系统中承担什么角色？ | Policy / Simulator / Augmentation |

关键原则：不同坐标轴回答不同问题，不能混成一个二选一分类。

## 3. Coupling：Cascaded 与 Joint

### 3.1 Cascaded

```text
观察和任务
→ 模块 A 生成未来或子目标
→ 模块 B 根据未来生成动作
```

它比较的是模块之间的阶段关系和接口。

### 3.2 Joint

```text
观察和任务
→ 共享或强耦合模型
→ 未来状态 + 动作
```

状态与动作共享表示、联合训练或通过强耦合结构相互约束。

## 4. Generation：AR、Diffusion 与 Flow

### 4.1 Autoregressive

\[
p(x_{1:n})=\prod_{i=1}^{n}p(x_i\mid x_{<i})
\]

按 token、动作或时间顺序逐步生成，前序输出成为后序条件。

### 4.2 Diffusion

```text
噪声
→ 多步去噪
→ 未来状态或动作
```

模型预测噪声、velocity 等去噪目标，由 Scheduler 逐步更新样本。

### 4.3 Flow

```text
简单初始分布
→ 学习速度场
→ 通过连续积分到达目标分布
```

Flow 只是生成方式。π0 用 Flow 生成连续 action chunk，并不因此自动成为状态—动作 Joint WAM。

### 4.4 前两个轴互不冲突

```text
Joint + AR
Joint + Diffusion
Cascaded + AR
Cascaded + Diffusion
```

都可能成立。学习者已能准确判断：共享 Transformer 按 token 生成状态和动作为 `Joint + AR`；视频扩散后接独立 inverse dynamics 为 `Cascaded + Diffusion`。

## 5. Representation：未来的表示形式

| 表示 | 例子 | 特点 |
|---|---|---|
| Pixel | RGB 图像、视频 | 直观但高维，包含大量任务无关细节 |
| Token | 离散图像或状态 IDs | 可用语言模型式 AR 预测 |
| Latent | VAE 视频 latent | 压缩、适合 Diffusion/Flow 与 Transformer |
| Feature | VLM hidden states、predictive features | 不必可视化，只保留任务相关信息 |
| Geometry | 点云、3D flow、occupancy、轨迹 | 显式描述三维结构和运动 |

因此 Joint WAM 不一定输出像素视频。只要未来表示能够支持动作生成、评价或规划，feature、latent 和 geometry 都可以有效。

## 6. Usage：Policy、Simulator 与 Augmentation

### 6.1 Policy

```text
观察和任务
→ 可执行动作
```

直接承担机器人控制输出。

### 6.2 Simulator

```text
当前状态 + 外部给定动作
→ 未来状态
```

Action-conditioned simulator 不一定是 Policy，因为动作由外部提供，它只回答“该动作会怎样”，通常不负责提出、评价或选择动作。

### 6.3 Augmentation

World Model 辅助已有 Policy：

- 训练时提供未来预测辅助损失；
- 规划时 rollout 并评价候选动作；
- 作为 model-based RL 的想象环境；
- 将世界预测能力蒸馏到低延迟 Policy。

所以 World-Model-Augmented VLA 部署时不必每一步生成 RGB 视频。它可以只运行吸收了预测监督的快速 Policy，或仅在规划时使用 feature/value 形式的世界预测。

## 7. 四条实用路线

### 7.1 Cascaded WAM / Predict-then-Act

```text
观察和任务
→ 未来视频/子目标
→ inverse dynamics / goal-conditioned Policy
→ 动作
```

常见描述：`(Cascaded, AR或Diffusion, Pixel或Latent, Policy)`。

### 7.2 Joint Video-Action Diffusion

```text
观察 + 任务 + 噪声未来/动作
→ 共享或耦合 denoiser
→ 未来状态 + 连续动作 chunk
```

典型四元组：

\[
(\text{Joint},\text{Diffusion},\text{Latent},\text{Policy})
\]

### 7.3 Autoregressive Action World Model

```text
图像 tokens + 语言 tokens + 状态 tokens + 动作 tokens
→ AR Transformer
→ 未来状态 tokens + 动作 tokens
```

典型四元组：

\[
(\text{Joint},\text{AR},\text{Token},\text{Policy})
\]

如果只根据外部动作滚动未来，Usage 也可能是 Simulator。

### 7.4 World-Model-Augmented VLA

```text
低延迟 VLA Policy 负责动作
+ World Model 提供训练、规划、评价、RL 或蒸馏信号
```

典型 Usage 是 Augmentation；Coupling、Generation 和 Representation 随具体系统变化。

四条路线不是互斥集合，因为路线名称可能分别突出耦合方式、生成方式或系统角色。

## 8. 四元组应用

### 8.1 基本案例

```text
共享 Transformer 按顺序生成未来图像 tokens 和动作 tokens，直接控制机器人
→ (Joint, AR, Token, Policy)
```

```text
共享 diffusion denoiser 联合预测未来 3D 点云轨迹和动作，
只用于给现有 VLA 候选动作评分
→ (Joint, Diffusion, Geometry, Augmentation)
```

其中 Point Cloud 是具体表示，标准 Representation 标签写作 Geometry。

## 9. 五个模型的暂定分类

以下是课程当前阶段的初步定位，Day 23、25、26 学习具体实现后再修正；不确定项应标问号而不是凭名称强行判断。

| 模型 | 暂定四元组 | 说明 |
|---|---|---|
| Genie | `(Modular/Cascaded-like, AR, Token, Simulator)` | latent code 控制自回归交互环境，不输出真实机器人动作 |
| LAPA | `(Staged/Cascaded-like, Classification/AR?, Latent Code, Policy)` | 分阶段提取 latent code、预训练 VLA 并微调真实动作，具体 decoder 需再核对 |
| GR-2 | `(Joint, AR, Token, Policy)` | 课程路线中归入 AR Action World Model，联合训练未来图像与动作轨迹 |
| π0 | `(非显式状态—动作联合, Flow, 无显式未来状态, Policy)` | Flow 生成连续 action chunk，不显式联合预测未来世界状态 |
| DreamZero | `(Joint, Diffusion, Video Latent, Policy)` | 联合视频未来和动作的扩散 WAM 路线 |

学习者能准确指出：Genie 的 Usage 是 Simulator，LAPA 是 Policy；最接近显式联合未来状态和动作的是 GR-2 与 DreamZero，Generation 分别为 AR 和 Diffusion。

## 10. 今日综合判断

根据分段回答完成终测，不重复已经覆盖的问题。

1. 已能说明 Cascaded/Joint 比较模块耦合，AR/Diffusion 比较输出生成过程。
2. 已能区分 Pixel、Token、Latent、Feature 和 Geometry。
3. 已能解释 action-conditioned simulator 为什么不等于 Policy。
4. 已理解 World Model 可以只作为 Augmentation，部署时不生成完整 RGB。
5. 已能用四元组分类假设系统，并识别 `Transformer` 是架构而不是 Generation 标签。
6. 已能对五个代表模型作初步定位，并允许在证据不足时保留问号。

## 11. 今日 5 句话

1. Cascaded/Joint 描述状态与动作模块怎样耦合，而 AR/Diffusion/Flow 描述输出怎样生成，两者不是互斥选项。
2. WAM 的未来可以表示为 Pixel、Token、Latent、Feature 或 Geometry，不必生成可观看 RGB 视频。
3. Action-conditioned Simulator 预测外部给定动作的后果，Policy 才负责直接产生可执行动作。
4. World-Model-Augmented VLA 可以只在训练或规划阶段使用世界模型，部署时保留低延迟 Policy。
5. 用 `(Coupling, Generation, Representation, Usage)` 四元组描述论文，可以避免把 Joint、AR、Simulator 等不同维度标签混为一谈。

## 12. 历史薄弱点复习结果

### 12.1 DDP All-Reduce：通过

学习者准确回答 all-reduce 同步的是梯度。完整因果链是：

```text
相同初始参数
+ all-reduce 后相同梯度
+ 相同 optimizer 状态和更新步骤
→ 各张 GPU 参数继续保持一致
```

### 12.2 小 Tokenizer 词表：通过

学习者准确回答：小词表通常使 token 序列长度增加，不是单个 embedding 维度增加。序列变长会增加 Transformer 计算和显存，其中标准 Attention 近似按 \(O(n^2)\) 增长。

## 13. 需要复习的薄弱点

1. **架构与生成方式**：Transformer 是网络架构；只有看到逐 token/时间顺序生成，才标为 AR。
2. **Usage 由实际系统职责决定**：同一个 World Model 可作为 Simulator，也可只作为 Augmentation。
3. **四元组允许未知项**：没有读 action decoder、未来表示或部署流程时，应写 `?` 并说明缺失证据。
4. **LAPA 的 Generation 轴**：仅凭 latent code 离散不能自动判定最终动作一定是 AR。

## 14. 过关判断

Day 21 **基本过关**。已经建立不互相打架的四坐标分类图，能够用四元组分析陌生系统。后续读具体论文时需要继续坚持“按实现证据分类，不按模型名称猜测”。

