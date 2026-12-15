# Day 14：CausVid / Self-Forcing 学习笔记

> 完成日期：2026-09-24  
> 主题：因果流式视频生成、Teacher–Student 蒸馏、Exposure Bias 与机器人闭环

## 1. 今天的目标

- 区分双向离线视频生成与因果流式视频生成。
- 将 Day 4 的 causal mask 和 KV cache 迁移到视频时间 chunk。
- 理解 CausVid 的双向 Teacher、因果 Student 与两类加速。
- 写出 exposure bias 的完整因果链并理解 Self-Forcing。
- 区分 streaming 与机器人 closed loop。

## 2. 双向离线生成与因果流式生成

双向视频模型通常让整段视频 latent 中的时间位置相互交互：

```text
时间块 c₂ 的表示
↔ 可以与 c₁、c₂、c₃、c₄ 的 latent 表示交互
```

这不一定意味着模型看到了真实未来帧，但当前位置依赖未来 latent 位置，因此需要准备和反复处理整段序列，不适合自然地逐段输出。

因果视频生成要求：

```text
生成时间块 c_i 时，只能访问 c_1…c_i
不能访问 c_(i+1)…c_n
```

四个时间 chunk 的 causal mask：

```text
1000
1100
1110
1111
```

视频中常称为块状下三角 mask，因为每个时间 chunk 内含有许多空间 tokens；矩阵中的一个 `1/0` 实际对应一整块 token-to-token 可见区域。

## 3. Causal Streaming 与 KV Cache

```text
已有 c₁,c₂,c₃
→ 生成 c₄
→ 缓存 c₁…c₄ 在每层、每个 Attention head 的 K/V
→ 新 Query 查询历史 K/V，生成 c₅
```

这让模型可以边生成边输出，并减少对历史 token 的重复计算。

机器人需要因果预测，是因为真实世界只能向前展开；时刻 `t` 无法获得尚未发生的 `o_(t+1)`。但 causal mask 只是必要条件，模型仍需动作接口、低延迟、规划和真实闭环。

## 4. CausVid 的 Teacher–Student 路线

```text
高质量、双向、多步 Diffusion Teacher
                    ↓
          ODE 初始化 + 分布匹配蒸馏
                    ↓
因果、自回归、Few-step Student
                    ↓
             KV cache 流式生成
```

### 4.1 Teacher

- 双向 Attention，整段时间位置可交互。
- 上下文建模强、生成质量高。
- 推理较慢，生成新内容依赖完整序列。
- 主要在训练阶段提供监督，不适合直接用于低延迟交互。

### 4.2 Student

- 只能访问过去和当前时间块。
- 按帧或 chunk 自回归生成。
- 使用 Few-step diffusion 降低单个 chunk 的采样延迟。
- 使用 KV cache 复用历史表示，支持持续生成。

### 4.3 Asymmetric Distillation

不对称体现在：Teacher 是双向、慢且上下文强的模型；Student 是因果、快且只能看历史的模型。目标不是把未来信息交给 Student，而是让它在因果约束下尽量接近 Teacher 的高质量生成分布。

CausVid 论文描述了将约 50-step Teacher 蒸馏到约 4-step Student；当前官方仓库中的部分配置展示 3-step 推理。数字可能随版本和配置变化，核心是从多步压缩到少步。[CausVid 论文](https://arxiv.org/abs/2412.07772)、[CausVid 官方仓库](https://github.com/tianweiy/CausVid)

## 5. 两类加速不能混为一谈

```text
Few-step diffusion：
减少生成一个时间 chunk 时的去噪迭代次数。

Causal Attention + KV cache：
减少向后扩展视频时对历史 token 的重复计算。
```

前者减少单段内部的扩散步骤，后者减少跨时间段扩展时的历史计算。

## 6. Exposure Bias

普通 teacher-forcing 式训练：

```text
使用真实 o₁ 预测 o₂
使用真实 o₁,o₂ 预测 o₃
使用真实 o₁,o₂,o₃ 预测 o₄
```

真实推理：

```text
生成 ô₂
→ 基于 ô₂ 生成 ô₃
→ 基于 ô₂,ô₃ 生成 ô₄
```

完整因果链：

```text
训练使用真实历史
→ 推理使用模型自身的不完美历史
→ 训练与推理的条件分布不一致
→ 模型进入训练时较少见的错误状态
→ 早期错误写入后续上下文和 KV cache
→ 长时生成误差持续累积
```

## 7. Self-Forcing

Self-Forcing 在训练中执行模型自己的自回归 rollout：

```text
模型生成 ô₂
→ 将 ô₂ 作为当前 rollout 的后续条件
→ 基于自生成历史产生 ô₃
→ 继续生成整个序列
→ 使用视频级整体信号进行训练
```

它的关键不是预先生成一批视频并加入静态数据集，而是训练时的后续预测真正依赖模型刚生成的前序输出，使训练运行方式更接近推理。[Self-Forcing 论文](https://arxiv.org/abs/2506.08009)、[Self-Forcing 官方仓库](https://github.com/guandeh17/Self-Forcing)

视频级整体训练信号关注跨帧一致性、错误累积和完整序列分布；单独逐帧检查可能无法发现每帧看似合理、整段却逐渐漂移的问题。

Self-Forcing只能缩小 train–test gap，不能保证永不出错、物理完全正确或机器人动作安全。

## 8. 与 WAM 的联系

```text
CausVid：
因果 + Few-step + KV cache
→ 提升流式预测速度并降低延迟

Self-Forcing：
训练时使用自身生成历史
→ 缩小 train–test gap，减缓长时 rollout 误差
```

WAM 在规划时可能连续想象：

```text
候选动作 a_t
→ 预测 ô_(t+1)
→ 基于预测状态继续 rollout
→ 评估整条候选轨迹
```

所以它既需要快速因果生成，也要能承受自生成历史中的偏差。

## 9. Streaming 不等于 Closed Loop

```text
纯 Streaming：
模型预测 → 基于自身预测继续预测 → 持续向前

机器人 Closed Loop：
真实观察 o_t
→ Policy 提出候选动作
→ WAM 预测后果
→ Planner 比较并选择 a_t
→ 机器人执行
→ 得到真实观察 o_(t+1)
→ 修正状态并重新决策
```

即使组合 CausVid 与 Self-Forcing，完整 WAM 仍需：

- 动作条件；
- 动作空间对齐；
- 动作与观察的时间对齐；
- Policy 和 Planner 接口；
- 风险、奖励或任务进度评估；
- 真实传感器闭环；
- 安全约束。

## 10. 今日综合判断

根据分段回答直接完成终测评分，不重复询问相同问题。

1. 已能区分双向离线生成和因果流式生成，并明确双向模型依赖未来 latent 位置、不一定看到真实未来帧。
2. 已能写出四 chunk causal mask；需由讲解补充“块状”来自每个时间 chunk 内的多个空间 tokens。
3. 已能准确复述 CausVid 的 Teacher/Student 特点以及 Few-step 与 KV cache 的不同作用。
4. 已理解 exposure bias 的误差累积和训练时未见不完美历史；完整表述仍应先明确“训练真实历史、推理自生成历史”。
5. 已能说明 CausVid 与 Self-Forcing 对 WAM 的互补价值，并区分 streaming 与 closed loop。

## 11. 今日 5 句话

1. 因果视频模型只能利用过去和当前时间块，而双向离线模型的当前表示可能依赖未来 latent 位置。
2. CausVid 用高质量双向多步 Teacher 蒸馏因果 Few-step Student，并借助 KV cache 支持低延迟流式生成。
3. Exposure bias 源于训练使用真实历史、推理使用自身生成历史，从而使早期小错误进入后续上下文并持续放大。
4. Self-Forcing 在同一次训练 rollout 中让后续预测依赖模型刚生成的历史，并用整体视频信号关注长时序列质量。
5. CausVid 和 Self-Forcing改善速度、因果性和长时稳定性，但完整 WAM 仍需要动作接口、规划评估、安全约束和真实闭环。

## 12. 历史薄弱点复习结果

### 12.1 LayerNorm：通过

LayerNorm 稳定的是每个 token 的隐藏表示或激活值的中心与尺度，不是直接归一化模型权重参数。

### 12.2 AdamW 解耦：未通过

正确边界：

```text
Adam 梯度更新：
梯度 → 一阶/二阶矩估计 → 自适应缩放 → 参数更新

Weight decay：
直接按照参数大小衰减参数
```

“解耦”表示 weight decay 不进入 Adam 的动量统计和自适应缩放路径。两者最终都会作用于参数，因此不是完全互不影响。

## 13. 需要复习的薄弱点

### 13.1 Self-Forcing 不是加入静态训练集

应固定为：模型刚生成的前序结果在同一次训练 rollout 中成为后续生成条件。

### 13.2 块状 Causal Mask

时间级 `1/0` 表示一整块空间 token 的可见关系，而不是每个时间 chunk 只有一个 token。

### 13.3 AdamW 的解耦含义

Weight decay 与 Adam 的 moment / adaptive scaling 路径解耦，但两项都会改变最终参数。

## 14. 过关判断

Day 14 基本过关。因果流式、CausVid、Exposure Bias、Self-Forcing 与 WAM 闭环之间的主线已经建立。历史复习中 LayerNorm 正确，AdamW 解耦遗忘，后者继续作为高频跨日复习项。
