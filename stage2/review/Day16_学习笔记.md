# Day 16：Genie 与 Latent Action Model 学习笔记

> 完成日期：2026-10-15  
> 主题：从无动作标签视频中发现离散 latent action，并形成可交互的世界模型

## 1. 今日目标

- 理解无动作标签的视频为什么仍能用于学习 latent action。
- 区分 Genie 的 Video Tokenizer、Latent Action Model 和 Dynamics Model。
- 理解 VQ 最近邻量化以及离散编号与连续 embedding 的关系。
- 区分训练时反推动作与交互时选择动作。
- 说明 latent action 可控但不一定能由机器人直接执行。

## 2. 无动作标签如何学习“动作”

带动作数据具有完整状态转移：

\[
(o_t,a_t,o_{t+1})
\]

无动作视频只有：

\[
(o_t,o_{t+1})
\]

虽然真实动作标签 \(a_t\) 不存在，但前后状态之间的变化仍然存在。Latent Action Model 比较相邻状态并提取一个能够解释变化的潜变量：

\[
(o_t,o_{t+1})\rightarrow z_t
\]

Dynamics Model 再使用它预测后续状态：

\[
(o_{\le t},z_t)\rightarrow \hat o_{t+1}
\]

如果 \(z_t\) 没有包含有用的变化信息，模型就难以区分从相同当前状态出发的不同未来，预测损失会推动编码器和 codebook 改进表示。

必须保留能力边界：\(z_t\) 概括的是能够解释画面变化的潜在状态转移因素，不保证恢复了真实动作。它也可能编码镜头移动、外部物体推动或自动动画。

## 3. Genie 的三个核心模块

```text
像素视频帧
→ Spatiotemporal Video Tokenizer
→ 离散视频 tokens

相邻视频 token 状态
→ Latent Action Model
→ 离散 latent action z_t

历史视频 tokens + latent action
→ Autoregressive Dynamics Model
→ 下一时刻视频 tokens
→ Video Decoder
→ 下一帧
```

### 3.1 Video Tokenizer

\[
o_t\rightarrow x_t
\]

将高维像素视频压缩为离散视频 tokens，描述当前画面内容和结构，不负责决定动作。

### 3.2 Latent Action Model

\[
(x_t,x_{t+1})\rightarrow z_t
\]

比较相邻状态，输出对帧间变化进行压缩的离散 latent action code。code 的“向左、向右、跳跃”等含义不是人工预先命名的，而是训练后从生成效果中观察出来的。

### 3.3 Dynamics Model

\[
(x_{\le t},z_t)\rightarrow \hat x_{t+1}
\]

根据历史状态和指定 latent action 预测未来状态，不负责自动判断哪个动作最好。

### 3.4 两套离散表示不能混淆

| 表示 | 描述对象 |
|---|---|
| Video tokens | 当前画面中有什么以及空间结构 |
| Latent action code | 相邻状态之间发生了什么变化 |

学习者能准确区分“一个描述画面，一个描述画面变化”。最初的数据流遗漏了 Dynamics Model 同时需要历史视频 tokens，现已补充为两条输入在 Dynamics Model 汇合。

## 4. VQ 最近邻量化

编码器首先提取连续变化向量：

\[
h_t=E(x_t,x_{t+1})
\]

设可学习 codebook 为：

\[
\mathcal C=\{e_1,e_2,\ldots,e_K\}
\]

计算平方距离并选择最近编号：

\[
d_k=\lVert h_t-e_k\rVert_2^2
\]

\[
z_t=\arg\min_k d_k
\]

要区分：

```text
h_t：编码器产生的连续变化向量
z_t：选中哪个 code 的离散整数编号
e_(z_t)：从 codebook 查出的连续向量，供神经网络计算
```

这与 `token ID → embedding lookup → 连续向量` 类似。离散编号形成有限的动作词表，连续 embedding 则可以参加矩阵乘法和 Attention。

## 5. VQ 手算

给定：

\[
h=[1.2,0.9]
\]

\[
e_1=[1.0,1.0],\quad e_2=[-1.0,0.0],\quad e_3=[0.0,2.0]
\]

距离分别为：

\[
d_1=(1.2-1.0)^2+(0.9-1.0)^2=0.05
\]

\[
d_2=(1.2+1.0)^2+(0.9-0)^2=5.65
\]

\[
d_3=(1.2-0)^2+(0.9-2.0)^2=2.65
\]

因此：

\[
z=1
\]

学习者正确算出 \(d_1\) 并选择 \(e_1\)，但最初将 \(d_2\) 错算为 `0.85`，原因是忽略了 \(1.2-(-1.0)=2.2\)。

两个相似变化的连续向量 \(h\) 往往彼此接近，并可能以同一个 codebook 向量为最近邻，因此被压缩为同一个 latent action。这是一种有损离散化：保留主要变化类别，可能舍弃强度等细节。

## 6. 训练与交互的信息方向

### 6.1 训练时：看结果，反推潜在变化因素

```text
(o_t, o_(t+1))
→ Latent Action Model 推断 z_t
→ Dynamics Model 使用 (o_≤t, z_t)
→ 重建或预测 o_(t+1)
```

### 6.2 交互时：选择 latent action，生成结果

```text
当前与历史状态 o_≤t
+ 用户或 agent 选择的 z_t
→ Dynamics Model
→ 生成尚未发生的 o_(t+1)
```

交互时 \(o_{t+1}\) 还不存在，因此不能再通过前后帧反推 \(z_t\)。同一个 code 在不同状态下也不保证产生完全相同的像素变化，因为未来由当前状态和 latent action 共同决定：

\[
p(o_{t+1}\mid o_{\le t},z_t)
\]

## 7. 可控不等于机器人可执行

选择不同的 \(z_t\) 能产生不同未来，所以 Genie 具有 latent-action controllability。但真实机器人需要具有明确物理含义的动作，例如关节位置、关节速度、末端位姿和夹爪命令。

```text
latent code z_t：
无固定单位、坐标系和控制周期

robot action a_t：
有确定维度、单位、坐标系和硬件接口
```

因此：

\[
z_t\neq a_t
\]

需要少量带真实动作的配对数据学习动作映射：

\[
g(o_t,z_t)\rightarrow a_t
\]

并在仿真或真实机器人上检查可执行性与安全性。

## 8. Policy、Dynamics Model 与 Planner

```text
Policy：根据观察和目标提出动作或候选动作
Dynamics Model / WAM：预测动作将造成什么未来
Planner：比较预测未来的成功、价值和风险，选择动作
```

学习者最初将“比较各动作价值并选择最好动作”归给 Policy；在模块应用题中已能正确判断：A 生成候选动作为 Policy，B 预测未来为 Dynamics Model，C 比较并选择为 Planner。

## 9. 今日综合判断

根据分段回答完成终测，不重复询问已经覆盖的问题。

1. 已理解 latent action 不是恢复真实标签，而是压缩能够解释状态变化的潜在因素。
2. 能区分 Video Tokenizer、Latent Action Model 和 Dynamics Model 的输入输出。
3. 能说明离散 code index 与连续 codebook embedding 的关系。
4. VQ 手算的最终 code 正确，但负数相减和完整平方距离需要更仔细。
5. 能区分训练时从前后状态反推 \(z_t\) 与交互时主动选择 \(z_t\)。
6. 能说明 latent action 需要真实动作映射才能控制机器人。
7. 经纠正后能在具体系统中正确区分 Policy、Dynamics Model 和 Planner。

## 10. 今日 5 句话

1. Genie 从相邻状态的变化中学习 latent action，而不是从无标签视频中恢复一个已知的真实动作标签。
2. Video Tokenizer 表示画面，Latent Action Model 表示状态变化，Dynamics Model 根据历史状态和 latent action 预测未来。
3. VQ 使用最近邻把连续变化向量映射成离散 code，再用该 code 对应的连续 embedding 参与神经网络计算。
4. 训练时模型看前后状态反推 latent action，交互时未来尚不存在，只能由用户或 agent 选择 latent action 来生成未来。
5. Latent action 可以控制生成方向，但必须与带单位、坐标系和硬件语义的真实动作空间对齐后才能控制机器人。

## 11. 历史薄弱点复习结果

### 11.1 Transformer 与 Scheduler：通过

学习者已准确回答：Transformer 预测噪声或 velocity；Scheduler 根据当前 \(x_t\)、时间步和模型预测计算 \(x_{t-1}\)。该项由高频调整为间隔复习。

### 11.2 Streaming 与 Closed Loop：部分通过

学习者正确说明 closed loop 会根据真实环境变化修正预测，但忘记流程一的名称，并将其联想到 Self-Forcing。

准确区分：

- 自回归 streaming：推理时把自己的预测作为历史并继续生成。
- Self-Forcing：训练时也让后续预测使用模型在同一次 rollout 中生成的历史。
- Closed loop：机器人执行后获得真实新观察，用它修正状态并重新决策。

## 12. 需要复习的薄弱点

1. **VQ 平方距离计算**：负数相减要加括号，并将每个分量平方后求和。
2. **Policy 与 Planner**：Policy 提出候选动作；Planner 利用预测结果比较和选择。
3. **Streaming、Self-Forcing 与 Closed Loop**：分别对应推理生成方式、训练方法和真实反馈控制循环。
4. **Latent-to-action alignment**：latent code 没有天然的机器人单位与坐标语义，需要配对动作数据学习映射。

## 13. 过关判断

Day 16 **基本过关**。Genie 的三模块、VQ 离散化、训练与交互方向以及 latent action 的能力边界已经建立。下一次学习前优先复习三个易混概念：streaming、Self-Forcing、closed loop。

