# Day 27：iVideoGPT、Vid2World 与 WorldVLA

> 今日目标：理解三种 AR/causal world-model 路线，区分“动作条件 Simulator”和“动作生成 Policy”，并比较 AR 与 Diffusion 的真实工程权衡。

## 1. 今天要回答的问题

```text
iVideoGPT 怎样把交互轨迹变成 token 序列？
Vid2World 怎样把离线视频扩散模型改成在线交互世界模型？
WorldVLA 怎样统一图像 token 与动作 token？
为什么前两个能预测动作后果，却不一定能直接提出动作？
```

## 2. 官方资料

- iVideoGPT 论文：https://arxiv.org/abs/2405.15223
- iVideoGPT 代码：https://github.com/thuml/iVideoGPT
- iVideoGPT 项目页：https://thuml.github.io/iVideoGPT/
- Vid2World 论文：https://arxiv.org/abs/2505.14357
- Vid2World 代码：https://github.com/thuml/Vid2World
- WorldVLA 论文：https://arxiv.org/abs/2506.21539
- WorldVLA 代码入口：https://github.com/alibaba-damo-academy/WorldVLA

## 3. iVideoGPT：把交互轨迹统一成 AR Tokens

iVideoGPT 将视觉观察、动作和奖励组织为 token 序列，用 next-token prediction 学习交互 dynamics：

\[
p(y_{1:N})=\prod_{i=1}^{N}p(y_i\mid y_{<i})
\]

它的关键不是普通逐帧 VQGAN，而是 context-conditioned compressive tokenization：

```text
context frames -> 保留场景外观
future frames  -> 只压缩相对 context 的动态变化
```

由于静态背景不必在每个未来帧重复编码，序列可以更短。它可做 action-conditioned video prediction、visual planning 和 model-based RL。

边界：如果动作是外部给定条件，模型输出未来观察和 reward，它主要是 Simulator/World Model；除非再接 Planner 或 Policy，否则不能直接控制机器人。

## 4. Vid2World：把视频 Diffusion 因果化

普通视频扩散常一次看到整段带噪视频，不天然适合在线逐步交互。Vid2World 做两件事：

### 4.1 Video Diffusion Causalization

改造架构和训练目标，使模型只能根据历史生成当前/未来帧，并能自回归 rollout。

### 4.2 Causal Action Guidance

预测第 `t` 帧时，把前一动作 `a_(t-1)` 注入对应时间位置：

\[
p(o_t\mid o_{\le t-1},a_{\le t-1})
\]

它还使用类似 classifier-free guidance 的条件/无条件预测来加强动作控制。简化写法：

\[
\epsilon_{guided}
=\epsilon_{uncond}
+s(\epsilon_{cond}-\epsilon_{uncond})
\]

逐步理解：

1. `epsilon_uncond` 给出不强调当前动作时的去噪方向；
2. `epsilon_cond` 给出考虑当前动作后的方向；
3. 两者差值表示动作带来的变化；
4. guidance scale `s` 放大这种变化；
5. `s` 过大也可能损害画面质量。

Vid2World 仍主要回答“给定动作后会发生什么”，所以先定位为 action-conditioned Simulator，而不是动作 Policy。

## 5. WorldVLA：统一图像和动作的 AR 模型

WorldVLA 把文本、图像和动作都离散化：

```text
text tokens
image tokens
7 action tokens：3 position + 3 angle + 1 gripper
-> unified autoregressive model
```

训练可抽象为：

\[
\mathcal L=\mathcal L_{action}+\alpha\mathcal L_{world}
\]

因为一张图像的 token 数远多于 7 个动作 token，需要系数 `alpha` 平衡两类监督。

论文还发现：若 chunk 中后续动作依赖先前预测动作，早期错误会传播。其 action attention mask 让当前动作只看文本和图像，不看先前动作，从而降低误差累积，并允许多个动作位置并行预测。

注意这个细节：模型整体采用 AR token 框架，但动作 chunk 的特殊 mask 可以取消动作之间的自回归依赖。因此不能只看论文标题就断言“每个动作一定串行生成”。

## 6. 三者定位

| 模型 | 未来表示 | 动作角色 | 主要生成方式 | 主要用途 |
|---|---|---|---|---|
| iVideoGPT | 压缩离散 video tokens | 输入条件，可与 reward 一起建模 | AR next-token | Simulator / Planning / MBRL |
| Vid2World | 连续 video latents | 逐帧动作条件 | Causal autoregressive rollout + Diffusion | Interactive Simulator |
| WorldVLA | 离散 image tokens | 也生成离散 action tokens | Unified AR，动作有特殊 mask | Joint Action World Model / Policy |

## 7. AR 与 Diffusion 不要做口号式比较

| 维度 | AR | Diffusion / Flow |
|---|---|---|
| 输出精度 | 离散 token 受 tokenizer 影响 | 可直接处理连续 latent/action |
| 延迟来源 | token 数与串行依赖 | 去噪/积分步数与单步模型成本 |
| 历史复用 | KV cache 方便 | 可缓存条件特征或 DiT 中间量 |
| 错误风险 | 早期 token 进入后续上下文 | 数值积分、去噪与模型偏差 |
| Scaling | 容易统一到 next-token 训练栈 | 易表达高维、多峰连续分布 |

真实延迟必须比较：

\[
T_{AR}\approx N_{token}\times t_{decode}
\]

\[
T_{diff}\approx N_{step}\times t_{denoise}
\]

这只是近似。并行 mask、KV cache、条件复用、模型大小和硬件都会改变结果，不能直接说 AR 一定快或 Diffusion 一定慢。

## 8. 2 小时安排

### 0-35 分钟：iVideoGPT

画出 context tokenizer、future tokenizer、动作和 reward 的序列关系。

### 35-75 分钟：Vid2World

解释 causalization 与 action guidance 分别解决什么，并手写 guidance 公式的四步含义。

### 75-105 分钟：WorldVLA

画出 text/image/action token 统一序列，并说明 action mask 为什么减少错误传播。

### 105-120 分钟：路线比较

为三个模型标注 `Simulator`、`Policy` 或二者兼具，并写出证据。

## 9. 今日输出物

```text
1. 三模型输入输出与四维坐标表
2. AR 与 Diffusion 的五维比较表
3. “Simulator 为什么不等于 Policy”的 150 字解释
4. 最适合做轻量代码阅读/推理的候选及原因
```

## 10. 今日自测

1. iVideoGPT 为什么不需要为每个未来帧重复编码完整静态背景？
2. Vid2World 的 causalization 与 action guidance 各自解决什么？
3. 给定动作预测未来，为什么还不能称为 Policy？
4. WorldVLA 为什么需要平衡 image loss 和 action loss？
5. 特殊 action mask 怎样改变动作 chunk 的依赖关系？
6. 哪些量共同决定 AR 与 Diffusion 的实际推理延迟？

## 11. 过关标准

- 能准确区分三个模型的动作是输入、输出还是二者兼有。
- 能解释 compressive tokenization 和 causal action guidance。
- 能说明 WorldVLA 的特殊 mask，而不是只复述“统一 AR”。
- 能用成本项比较 AR 与 Diffusion，不使用“一定更快”式结论。
