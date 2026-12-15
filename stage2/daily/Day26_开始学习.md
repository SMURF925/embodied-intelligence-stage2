# Day 26：Cosmos Policy 与 DreamZero

> 今日目标：理解两种 Joint Video-Action 方案怎样把预训练视频模型变成可执行 Policy，并区分 Joint、Autoregressive、Diffusion 和 Flow 这些不同维度。

## 1. 今天要回答的问题

```text
Cosmos Policy 怎样在不增加专用 Action Head 的情况下生成动作？
DreamZero 为什么可以同时是 Autoregressive 和 Flow Matching？
两者怎样让视频未来与动作对齐？
哪一个更适合当前阶段做最小复现？
```

## 2. 官方资料

- Cosmos Policy 论文：https://arxiv.org/abs/2601.16163
- Cosmos Policy 代码：https://github.com/NVlabs/cosmos-policy
- DreamZero 论文：https://arxiv.org/abs/2602.15922
- DreamZero 代码：https://github.com/dreamzero0/dreamzero

阅读顺序：先读两篇 Abstract 和方法图，再读 Cosmos Policy 的 Latent Frame Injection、DreamZero 的 Model Architecture，最后查两个仓库的硬件要求。

## 3. Cosmos Policy：把所有模态编码成 Latent Frames

Cosmos Policy 从 `Cosmos-Predict2-2B` 视频扩散模型出发，把以下变量都放进视频模型原有的 latent-frame 序列：

```text
当前图像与本体状态 s
-> action chunk a
-> future state s'
-> future value V(s')
```

新增模态被归一化并复制到与视频 latent frame 相同的空间尺寸，因此可以使用同一个 DiT 和扩散目标处理，而不必额外设计独立 Action Head。

它能学习三类条件分布：

\[
\text{Policy: }p(a,s',V(s')\mid s)
\]

\[
\text{World Model: }p(s',V(s')\mid s,a)
\]

\[
\text{Value: }p(V(s')\mid s,a,s')
\]

直接控制时只取动作；规划时采样多个候选动作，预测各自未来与 value，再执行最高价值候选：

\[
a^*=\arg\max_{a_i}\hat V(\hat s'_i)
\]

注意：它可以并行生成动作、未来和值，也可以按 latent-frame 顺序自回归解码。`Diffusion` 描述每组 latent 如何从噪声恢复，`parallel/AR` 描述不同组之间怎样安排生成，两者不矛盾。

## 4. DreamZero：Autoregressive Video Diffusion + Joint Flow

DreamZero 的输入包括视觉历史、语言和本体状态：

```text
视觉历史 -> VAE video latents
语言 -> text encoder
本体状态 -> state encoder
                  |
                  v
        autoregressive DiT
          /             \
 future video decoder   action decoder
```

它按时间 chunk 自回归生成，但在每个 chunk 内使用 Flow Matching 联合去噪视频 latent 和动作。因此：

- `Autoregressive`：当前 chunk 依赖历史 chunk；
- `Flow Matching`：当前 chunk 内从噪声沿速度场生成视频与动作；
- `Joint`：共享模型预测两种模态的联合速度。

令联合变量为：

\[
x=[z,a]
\]

其中 `z` 是未来视频 latent，`a` 是动作。简化的直线路径为：

\[
x^\tau=\tau x+(1-\tau)\epsilon
\]

逐步求导：

\[
\frac{dx^\tau}{d\tau}
=\frac{d}{d\tau}[\tau x+(1-\tau)\epsilon]
=x-\epsilon
\]

联合损失可记为：

\[
\mathcal L=\left\|v_\theta(x^\tau,c,\tau)-(x-\epsilon)\right\|^2
\]

这里同一个速度场目标同时包含视频和动作分量。闭环时，每执行一个 action chunk，就用新的真实观察替换历史中的预测画面，降低长期误差累积。

## 5. 两者对比

| 项目 | Cosmos Policy | DreamZero |
|---|---|---|
| 视频底座 | Cosmos-Predict2-2B | 14B image-to-video diffusion backbone |
| 动作表示 | 注入为 video latent-shaped frame | 连续动作，与视频 latent 联合 Flow |
| 未来表示 | 图像 + 本体状态 latent frames | VAE video latents |
| 生成组织 | Diffusion；可并行或左到右 | chunk 间 AR，chunk 内 Flow |
| 系统角色 | Policy + World Model + Value + Planning | Joint WAM Policy |
| 闭环 | 可直接执行，也可 best-of-N | 执行 chunk 后用真实观察更新历史 |
| 官方推理门槛 | LIBERO 基础推理约 6.8 GB NVIDIA 显存 | 官方仓库要求至少 2 张 CUDA GPU |
| 官方训练门槛 | 论文训练使用多张 80 GB GPU | 14B 训练/微调，成本很高 |

硬件数字以仓库当前 README 为准。你的本机没有 NVIDIA CUDA，因此“本地完整运行”和“云端单卡推理”必须分开判断。

## 6. 四维坐标练习

先独立填写，再对照论文：

| 模型 | Coupling | Generation | Representation | Usage |
|---|---|---|---|---|
| Cosmos Policy |  |  |  |  |
| DreamZero |  |  |  |  |

参考方向：

```text
Cosmos Policy：Joint；Latent Diffusion；多模态 Latent Frames；Policy/Planning
DreamZero：Joint；AR chunks + Flow；Video Latent + Continuous Action；Policy
```

## 7. 2 小时安排

### 0-25 分钟：看方法图

画出两个模型的输入、动作、未来和输出顺序。

### 25-55 分钟：读 Cosmos Policy

解释 latent-frame injection 为什么能复用视频 DiT，并写出三类条件分布。

### 55-90 分钟：读 DreamZero

解释为什么 `AR + Flow` 不冲突，并推导联合变量的 Flow 目标。

### 90-110 分钟：查复现条件

分别记录 checkpoint、CUDA、GPU 数量、数据和评测环境。

### 110-120 分钟：闭卷比较

不用看资料，用五句话说出两个方法最本质的差别。

## 8. 今日输出物

```text
1. 两个模型的数据流图
2. 完整四维分类表
3. “AR 与 Flow 为什么不冲突”的 150 字解释
4. 复现难度判断：本机 / 云单卡 / 云多卡
5. 我更愿意先复现：________，原因：________
```

## 9. 今日自测

1. Cosmos Policy 为什么不需要单独增加 Action Head？
2. `p(a,s',V|s)` 与 `p(s',V|s,a)` 分别承担什么职责？
3. DreamZero 的 AR 发生在哪个维度，Flow 又发生在哪个过程？
4. Joint loss 为什么仍不能自动保证视频与动作语义完全对齐？
5. 为什么论文训练成本和 checkpoint 推理成本必须分开记录？

## 10. 过关标准

- 能准确画出两种 Joint Video-Action 数据流。
- 能从联合插值逐步推出目标速度。
- 不再把 AR、Diffusion、Flow 当成只能三选一的同层标签。
- 能依据官方仓库硬件条件，而不是论文效果，判断自己的复现层级。
