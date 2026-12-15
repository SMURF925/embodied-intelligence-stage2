# Day 26：Cosmos Policy 与 DreamZero

> 完成日期：2026-11-06  
> 主题：理解两种 Joint Video-Action 方案如何把视频模型变成可执行 Policy，并区分 Joint、AR、Diffusion 与 Flow

## 1. 今日核心结论

- Cosmos Policy 把动作、本体状态、未来状态和 Value 都编码成与视频 latent 相同规格的 Latent Frames，复用同一个视频 DiT 与扩散目标。
- DreamZero 在时间 chunk 之间自回归，在单个 chunk 内用 Flow Matching 联合生成未来视频 latent 与连续动作。
- Joint、AR、Diffusion、Flow、Latent Frame 和 Policy 属于不同分类维度，不需要三选一。
- 共享模型或联合 loss 不自动保证视频与动作语义对齐，仍需干预、打乱、消融和真实执行验证。
- 当前合理复现顺序是小张量机制 → Cosmos checkpoint 推理 → 资源充足时再考虑微调。

## 2. 分类维度

| 维度 | 回答的问题 | 示例 |
|---|---|---|
| Coupling | 视频和动作怎样关联 | Joint |
| Generation | 输出怎样产生 | AR、Diffusion、Flow |
| Representation | 信息怎样表示 | Latent Frames、Video Latent、Continuous Action |
| Usage | 系统拿来做什么 | Policy、World Model、Value、Planning |

因此一个系统可以同时是：

```text
Joint + AR + Flow + Video Latent + Policy
```

## 3. Cosmos Policy：Latent-Frame Injection

普通视频扩散模型处理：

```text
带噪视频 latent frames
→ DiT
→ 预测去噪方向
→ 视频 latent frames
```

Cosmos Policy 把新增模态统一成 latent-frame 规格：

```text
动作向量
→ 归一化、投影、空间复制
→ Action Latent Frames

本体状态
→ 归一化、投影、空间复制
→ State Latent Frames

Value
→ 编码、空间复制
→ Value Latent Frames
```

统一序列可表示为：

```text
当前图像与本体状态 frames
→ action frames
→ future-state frames
→ value frames
```

它不需要独立的大型 Action Head，但仍需要动作编码和解码，将真实动作映射到 latent frames 并从生成结果恢复动作。

## 4. Cosmos 的三种条件分布

Policy：

\[
p(a,s',V(s')\mid s)
\]

已知当前状态，同时生成动作、未来状态和值。

World Model：

\[
p(s',V(s')\mid s,a)
\]

已知当前状态和候选动作，预测动作后果和值。

Value：

\[
p(V(s')\mid s,a,s')
\]

已知状态转移，评价结果质量。

## 5. Best-of-N 与 Model Exploitation

```text
读取当前状态
→ 采样 N 个候选动作
→ 预测每个动作的未来状态和值
→ 选择预测 Value 最高者
→ 执行
→ 读取真实新观察
→ 重复
```

\[
a^*=\arg\max_{a_i}\hat V(\hat s'_i)
\]

若危险动作被系统性高估，Planner 会主动选择这个高分错误区域，放大模型偏差，即 model exploitation。

## 6. Cosmos 中 Diffusion 与 AR/Parallel

- Diffusion：每一组 latent frames 内部怎样从噪声恢复。
- AR / Parallel：动作、未来、Value 等不同组按照什么顺序生成。

```text
Parallel：多个模态组一起生成

AR：先动作 → 再未来 → 再 Value
```

因此 Diffusion 与 AR/Parallel 不冲突。

## 7. DreamZero：AR Chunks + Joint Flow

```text
视觉历史 → VAE Video Latents
语言 → Text Encoder
本体状态 → State Encoder
                │
                ▼
       Autoregressive DiT
        ├── Future Video
        └── Continuous Action
```

三个标签：

- Autoregressive：当前时间 chunk 依赖历史 chunk。
- Flow Matching：当前 chunk 内从噪声逐渐生成。
- Joint：共享模型联合预测视频和动作的速度分量。

联合变量：

\[
x=[z,a]
\]

插值：

\[
x^\tau=\tau x+(1-\tau)\epsilon
\]

目标速度：

\[
u=x-\epsilon
\]

联合损失：

\[
\mathcal L
=\left\|v_\theta(x^\tau,c,\tau)-(x-\epsilon)\right\|^2
\]

概念上也可拆成：

\[
\mathcal L
=\lambda_z\mathcal L_{video}
+\lambda_a\mathcal L_{action}
\]

若视频维度或 \(\lambda_z\) 过大，视频 loss 可能主导训练，造成视频预测较好但动作控制变弱。可使用模态归一化、loss 权重、按元素平均、梯度监控和自适应平衡缓解。

## 8. 联合 Flow 手算

例一：

\[
x=[2,-1],\quad\epsilon=[0,1],\quad\tau=0.25
\]

\[
x^{0.25}=0.25[2,-1]+0.75[0,1]=[0.5,0.5]
\]

\[
u=[2,-1]-[0,1]=[2,-2]
\]

例二：

\[
x=[4,0],\quad\epsilon=[0,2],\quad\tau=0.5
\]

\[
x^{0.5}=[2,1],\qquad u=[4,-2]
\]

例三，终测纠错：

\[
x=[1,3],\quad\epsilon=[-1,1],\quad\tau=0.5
\]

\[
x^{0.5}=0.5[1,3]+0.5[-1,1]=[0,2]
\]

\[
u=[1-(-1),3-1]=[2,2]
\]

学习者第一次将 \(x^{0.5}\) 写成 `[0,1]`，定向复测后已修正。

## 9. DreamZero 闭环

```text
历史真实观察
→ 联合生成 Future Video + Action Chunk
→ 执行 Action Chunk 的一部分或一段
→ 读取真实新观察
→ 用真实观察更新模型历史
→ 生成下一 Chunk
```

如果一直使用预测视频作为历史，小误差会进入后续 chunk 并累积。真实观察可以把预测重新锚定到现实环境。

## 10. 四维分类

| 模型 | Coupling | Generation | Representation | Usage |
|---|---|---|---|---|
| Cosmos Policy | Joint | Latent Diffusion；组间可 Parallel/AR | 多模态 Latent Frames | Policy / World Model / Value / Planning |
| DreamZero | Joint | Chunk 间 AR + Chunk 内 Flow | Video Latent + Continuous Action | Joint WAM Policy |

DreamZero 虽能预测未来视频，但其主要部署用途是输出可执行动作并进行闭环控制，因此 Usage 记为 Joint WAM Policy，而不是独立 Simulator。

## 11. Joint 不等于语义自动对齐

共享 DiT 或联合速度场仍可能只是分别拟合两个标签。验证方法：

### Action Intervention

固定相同状态，改变候选动作，检查未来是否按动作方向稳定变化。

### Action Shuffle

打乱动作与未来状态配对。若性能几乎不下降，模型可能没有真正利用动作条件。

### Future-Loss Ablation

移除未来预测 loss，比较闭环控制成功率。明显下降说明未来监督对控制有帮助。

### Real-Execution Consistency

比较模型预测未来与执行对应动作后的真实观察。

学习者最终能准确说出 Action Shuffle 和 Future-Loss Ablation 的判断逻辑。

## 12. 复现路线

按课程材料记录：Cosmos Policy 基础推理约需 6.8 GB NVIDIA 显存；DreamZero 官方仓库至少两张 CUDA GPU。实际运行前需重新核对官方 README。

当前建议：

```text
第一步：小张量复现 Latent-Frame Injection 与 Joint Flow
→ 第二步：云端单卡运行 Cosmos Policy checkpoint
→ 第三步：资源充足时再考虑微调
```

本机没有 NVIDIA CUDA，不适合完整运行两套官方模型；完整训练也远超当前最小复现范围。

## 13. 五句总结

1. Cosmos Policy 将动作、未来状态和值统一编码成 Latent Frames，复用视频 DiT 和扩散目标。
2. 它可作为 Policy、World Model 和 Value，并通过 Best-of-N 比较候选动作。
3. DreamZero 在 chunk 间自回归，在 chunk 内用 Flow 联合生成视频 latent 与连续动作。
4. 联合建模仍需处理损失平衡和语义对齐，并用干预、打乱、消融与真实执行验证。
5. 当前复现应先做小张量机制，再尝试较轻量的 Cosmos checkpoint，而不是完整训练。

## 14. 当前薄弱点

### 近期复习

- Cosmos Policy 完整四维分类，尤其 Usage 包括 Policy / World Model / Value / Planning。
- DreamZero 的 Usage 是 Joint WAM Policy，不因预测视频就自动标为独立 Simulator。
- 联合 Flow 的逐元素插值计算，避免漏加某个分量。
- Joint、共享 Backbone、联合 loss 与“语义对齐”是不同层次。

### 已通过，转为间隔复习

- π 系列五个关键词本次准确闭卷写出。
- 混合 WAM 闭环能补出 Action Head 与新真实观察。
- Action Shuffle 与 Future-Loss Ablation 的验证逻辑。

## 15. 今日结论

完成情况：**基本过关**  
掌握最好：AR/Flow/Diffusion 的正交关系、复现层级、对齐验证。  
需要复习：两模型四维分类和联合 Flow 向量手算。  
一句核心因果链：**视频预训练底座 → 联合表示视频与动作 → 生成未来和可执行动作 → 验证真正耦合 → 执行后用真实观察闭环纠偏。**
