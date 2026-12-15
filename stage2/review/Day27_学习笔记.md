# Day 27：iVideoGPT、Vid2World 与 WorldVLA

> 完成日期：2026-11-07  
> 主题：理解三种 AR/causal world-model 路线，区分动作条件 Simulator 与动作生成 Policy

## 1. 今日核心边界

```text
iVideoGPT：
外部动作 → 未来观察与 Reward
→ Simulator / World Model，可支持 Planning 与 MBRL

Vid2World：
历史观察 + 外部动作 → 因果未来视频
→ Interactive Simulator

WorldVLA：
统一图像与动作 token，并输出动作
→ Joint Action World Model / Policy
```

给定动作预测后果，不等于模型会主动提出动作。Simulator 回答“做了会怎样”，Policy 回答“现在应该做什么”。

## 2. iVideoGPT：交互轨迹的 AR Tokens

概念序列：

```text
Context Visual Tokens
→ Action Token a_t
→ Future Visual Tokens o_(t+1)
→ Reward Token r_t
→ Action Token a_(t+1)
→ ...
```

自回归分解：

\[
p(y_{1:N})=\prod_{i=1}^{N}p(y_i\mid y_{<i})
\]

当前 token 只能依赖前面的视觉、动作和 reward token。

## 3. Context-Conditioned Compressive Tokenization

```text
Context Frames
→ 保存场景外观、静态背景、物体与机器人外观

Future Frames
→ 在 Context 条件下
→ 主要保存相对于 Context 的动态变化
```

它不是简单像素相减，而是学习得到的条件压缩表示。静态墙壁、桌面等信息不必在每个未来帧重复编码，因此序列更短。

### 终测手算

完整一帧 200 tokens，5 个未来帧各需 30 dynamic tokens：

普通逐帧编码：

\[
5\times200=1000
\]

Context 加动态编码：

\[
200+5\times30=350
\]

学习者第一次误算为 320，定向复测后答对 350。压缩利用的是未来帧之间重复的静态视觉冗余。

## 4. iVideoGPT 的 Usage

给定动作后，它可预测：

\[
p(o_{t+1},r_t\mid o_{\le t},a_{\le t})
\]

可以支持：

- Action-conditioned video prediction；
- Visual planning；
- Model-Based RL；
- 候选动作后果模拟。

但模型主要是 Simulator / World Model。Planning 与 MBRL 是下游用途，不代表 iVideoGPT 本身一定就是 Planner 或 Policy。

## 5. Vid2World：Video Diffusion Causalization

普通离线视频扩散可能一次看到整段带噪视频。Vid2World 将其改造成只能根据历史逐步 rollout：

\[
p(o_{1:T})=\prod_{t=1}^{T}p(o_t\mid o_{<t})
\]

生成 \(o_t\) 时可以看历史，不能偷看未来。

Causalization 解决的是“无法自然在线逐步生成”的问题，不直接保证高频实时性；延迟仍受去噪步数、模型大小和硬件影响。

## 6. Causal Action Guidance

正确时间关系：

```text
观察 o_(t-1)
→ 执行动作 a_(t-1)
→ 得到观察 o_t
```

因此：

\[
p(o_t\mid o_{\le t-1},a_{\le t-1})
\]

预测 \(o_t\) 时注入 \(a_{t-1}\)，而不是尚未发生的 \(a_t\)。

动作 guidance：

\[
\epsilon_{guided}
=\epsilon_{uncond}
+s(\epsilon_{cond}-\epsilon_{uncond})
\]

- \(s=0\)：无条件预测；
- \(s=1\)：普通条件预测；
- \(s>1\)：放大动作条件带来的差异。

### 手算一

\[
1.0+2(0.6-1.0)=0.2
\]

### 手算二

\[
0.4+3(0.1-0.4)=-0.5
\]

学习者两次均计算正确。Scale 过大会使结果偏离数据分布，造成不真实动态、画面质量下降或不稳定。

## 7. WorldVLA：统一图像与动作 Tokens

```text
Text Tokens
+ Image Tokens
+ 7 Action Tokens
→ Unified Autoregressive Model
```

7 个动作 token：

```text
3 Position + 3 Angle + 1 Gripper
```

联合损失：

\[
\mathcal L
=\mathcal L_{action}
+\alpha\mathcal L_{world}
\]

Image tokens 远多于 action tokens，若不分别平均或调权重，图像监督可能仅凭数量主导训练，造成世界预测较好但动作学习不足。

缓解方式：模态内平均、调整 \(\alpha\)、监控梯度、动态 loss balancing。

## 8. 特殊 Action Attention Mask

普通动作 AR：

\[
p(a_i\mid c,a_{<i})
\]

特殊 mask：

\[
p(a_i\mid c)
\]

其中 \(c\) 是文本和图像条件。每个动作位置可看视觉语言上下文，但不能读取其他动作 token。

效果：

- 早期错误动作不会成为后续动作条件；
- 多个动作位置可并行预测；
- 整体仍可处于统一 AR 框架中。

代价：动作 token 之间的显式依赖减弱，可能影响动作维度的连续性和协调逻辑。模型仍可通过共同视觉语言条件和共享隐藏表示间接协调。

## 9. 三模型四维定位

| 模型 | Coupling | Generation | Representation | Usage |
|---|---|---|---|---|
| iVideoGPT | Action-conditioned | AR next-token | 压缩离散 Video Tokens + Action/Reward Tokens | Simulator / World Model；支持 Planning/MBRL |
| Vid2World | Action-conditioned | Causal Rollout + Diffusion | Continuous Video Latents | Interactive Simulator / World Model |
| WorldVLA | Joint | Unified AR；Action Mask 允许动作并行 | 离散 Image Tokens + Action Tokens | Joint Action World Model / Policy |

学习者首轮把 `World Model` 填入 Coupling，并把 Vid2World Representation 写成多模态 token；定向复测后已能写出 `Action-conditioned / Causal Rollout + Diffusion / Continuous Video Latents / Interactive Simulator`。

## 10. AR 与 Diffusion 工程权衡

近似延迟：

\[
T_{AR}\approx N_{serial-token}\times t_{decode}
\]

\[
T_{diff}\approx N_{denoise-step}\times t_{denoise}
\]

例：

\[
T_{AR}=100\times3\text{ ms}=300\text{ ms}
\]

\[
T_{diff}=20\times12\text{ ms}=240\text{ ms}
\]

这个例子中 Diffusion 更快，说明不能用“AR 一定快、Diffusion 一定慢”的口号判断。

真实延迟还取决于：

- 模型大小和单次前向成本；
- 并行 mask；
- KV cache 或条件特征复用；
- Tokenizer / latent 分辨率；
- 硬件吞吐和内存带宽；
- 批大小与调度实现。

学习者准确列出硬件吞吐、内存带宽和批大小。

## 11. 英文复合词中的连字符

连字符常把多个词绑定成一个前置复合修饰语：

- `action-conditioned model`：以动作为条件的模型；
- `closed-loop control`：闭环控制；
- `next-token prediction`：下一 token 预测；
- `high-frequency action`：高频动作。

普通形容词或固定名词组合通常不需要：

- `causal rollout`；
- `video latent`；
- `world model`。

谓语形式通常写作 `the model is conditioned on actions`。论文风格可能不完全统一，连字符通常不改变模型技术分类。

## 12. 五句总结

1. iVideoGPT 用 Context 保存静态外观、用 Future Dynamic Tokens 压缩相对变化，并以 AR 序列学习交互 dynamics。
2. Vid2World 通过视频扩散因果化实现逐步 rollout，并用 Causal Action Guidance 加强动作对未来的控制。
3. iVideoGPT 和 Vid2World 的动作主要是外部条件，因此主要属于 Simulator，而不是直接动作 Policy。
4. WorldVLA 统一图像与动作 token，并用特殊 Action Mask 减少动作错误传播、允许动作并行预测。
5. AR 与 Diffusion 的真实延迟由串行 token、去噪步数、单步成本、缓存、并行和硬件共同决定。

## 13. 当前薄弱点

### 近期复习

- iVideoGPT 是 Simulator / World Model，可支持 Planning，但不等于它自己就是 Planner。
- Vid2World 四维分类：Action-conditioned、Causal Rollout + Diffusion、Continuous Video Latents、Interactive Simulator。
- Compressive tokenization 的 token 数手算要包含一次 Context 成本。
- 四维分类中 `World Model` 属于 Usage，不属于 Coupling。

### 已通过，转为间隔复习

- π 系列五个关键词继续正确。
- Binning 的 \(\Delta\)、index 与半 bin 最大误差本次全部正确。
- DreamZero Generation 与 Representation 定向复测通过。

## 14. 今日结论

完成情况：**基本过关**  
掌握最好：Action Guidance、WorldVLA Action Mask、AR/Diffusion 延迟比较。  
需要复习：三模型四维分类和 Context 压缩手算。  
一句核心因果链：**动作作为条件 → World Model 预测后果；模型输出动作 → Policy 控制；统一 token 不改变这一职责边界。**
