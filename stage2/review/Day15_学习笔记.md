# Day 15：视频生成到 WAM 的桥接总结

> 完成日期：2026-10-08  
> 主题：串联 Day 9–14，设计从 Video DiT 到 Action-Conditioned WAM 的改造路线

## 1. 今日目标

- 串联 DDPM、DiT、Sora/Cosmos、CogVideoX/Open-Sora、CausVid/Self-Forcing。
- 总结视频生成已经提供的能力，以及距离 WAM 的关键缺口。
- 为 Video DiT 设计动作注入、结果评分、因果推理和闭环控制接口。
- 理解 latent action 为什么能把大量无动作视频接入控制学习。

## 2. Day 9–14 技术路线

```text
DDPM
→ 提供扩散生成范式

DiT
→ 用 Transformer 处理带噪 latent tokens、预测噪声或 velocity

Sora / Cosmos
→ 将视频生成扩展为大规模时空建模和世界预测基础

CogVideoX / Open-Sora
→ 提供更开放、可阅读、可复现和可改造的视频模型实现

CausVid / Self-Forcing
→ 改善因果流式速度，并缩小训练与自回归推理的分布差异
```

DiT 只是核心网络，不是完整视频生成系统。完整系统还需要 VAE、文本编码器、scheduler、采样循环和输出解码等组件。

## 3. 视频生成已经提供的能力

- 用 3D VAE 将像素视频压缩到时空 latent。
- 用 spacetime patches 将 latent 变成 Transformer tokens。
- 用 Transformer 建模跨空间、跨时间和跨条件的信息关系。
- 用 diffusion / scheduler 逐步得到未来视频 latent。
- 根据文本条件生成具有一定时间连续性的未来视觉状态。
- 通过因果 Attention、Few-step sampling 和 KV cache 支持更快的流式预测。

这些能力让视频生成成为 WAM 的世界预测底座，但视觉上合理的未来并不等于可执行、可评估和安全的机器人控制。

## 4. 视频生成到 WAM 的六个缺口

| 缺口 | 为什么重要 |
|---|---|
| action condition | 模型必须知道“假设执行了什么动作”，才能预测动作造成的未来 |
| action space alignment | 条件必须对应真实可执行的关节、夹爪、速度或末端位姿，而不只是动作文本 |
| causal streaming | 机器人只能使用过去和当前信息，并需要低延迟持续预测 |
| closed-loop correction | 执行后必须读取新的真实观察，修正纯模型 rollout 的误差 |
| planning/value/policy interface | 需要生成候选动作、预测后果，并按成功、收益和风险选择动作 |
| real robot data and evaluation | 必须用真实动作、传感器、失败和安全数据验证系统是否真正可执行 |

额外的重要接口包括动作—观察时间同步、坐标系与单位统一、碰撞约束、分布外检测和不确定性估计。

## 5. 我的 WAM 改造方案

### 5.1 训练样本

```text
输入：历史观察 o_≤t + 文本目标 g + 候选动作序列 a_t:t+H
输出：动作条件未来 o_(t+1):t+H + success/value/risk
```

### 5.2 Action Encoder 与时间对齐注入

把真实物理动作编码成向量：

```text
关节角 / 关节速度 / 末端位姿 / 夹爪状态
→ Action Encoder
→ time-aligned action embeddings
```

学习目标是：

\[
(o_t,a_t)\rightarrow o_{t+1}
\]

学习者选择时间对齐注入，理由正确：模型更容易识别当前动作与随后环境变化之间的对应关系。

需要同时区分：

- **动作空间对齐**：动作数值和坐标含义对应真实机器人的控制接口。
- **时间对齐**：动作 \(a_t\) 与观察 \(o_t\) 以及结果 \(o_{t+1}\) 同步。

### 5.3 输出未来，也输出评价

WAM 不应只生成未来视频，还可以增加：

- 成功概率；
- value / reward；
- 碰撞或安全风险；
- 任务完成程度。

未来视频回答“将发生什么”，评价头回答“这个结果好不好”。

### 5.4 因果流式闭环

```text
真实观察 o_t
→ Policy 提出候选动作
→ WAM 预测每个动作的未来与评分
→ Planner 选择动作
→ 机器人执行
→ 获得新的真实观察 o_(t+1)
→ 修正预测并重新决策
```

学习者正确选择因果流式推理，但最初理由只描述了“基于自己的预测继续预测”。那是自回归 streaming；真正的 closed loop 还必须在执行后使用新的真实观察纠偏。

## 6. 主要风险与检查方法

### 6.1 评分不可靠

风险：模型生成的视频看起来合理，但 success/value/risk 不能正确评价候选动作。

检查：在独立测试集上比较评分与真实成功、碰撞和奖励；重点检查多个候选动作的排序是否正确，以及高分结果是否真的具有较高成功率。

### 6.2 动作对齐错误

风险：时间戳错位、坐标系不一致或单位错误，使模型学到错误因果关系。

检查：核对时间戳、控制频率、单位和坐标变换；可视化回放动作与对应视频帧，确认动作发生后才出现预期结果。

## 7. Latent Action：无动作视频到控制学习的桥

大量互联网或示范视频只有状态变化：

\[
(o_t,o_{t+1})
\]

却没有机器人动作 \(a_t\)，因此不能直接监督：

\[
p(o_{t+1}\mid o_t,a_t)
\]

Latent action 从状态转移中推断潜在变化因素：

\[
(o_t,o_{t+1})\rightarrow z_t
\]

再学习：

\[
(o_t,z_t)\rightarrow \hat o_{t+1}
\]

学习者已经准确理解：\(z_t\) 可以表示导致状态变化的潜在控制因素，但不能保证它是机器人可以直接执行的关节或末端控制命令。

获得少量带真实动作的数据后，可以形成 \((z_t,a_t)\) 配对并训练映射器：

\[
g(z_t,o_t)\rightarrow \hat a_t
\]

用真实动作监督该映射，并最终在仿真或真实机器人上验证。加入 \(o_t\) 是因为同一种潜在变化在不同机器人状态下可能需要不同控制量。

## 8. 视频生成到 WAM 的完整桥接图

```text
像素观察视频
→ 3D VAE：pixels → latent
→ Spacetime patch embedding：latent → tokens
→ Video DiT：时空与条件建模
→ Causal / Few-step / KV cache：低延迟未来预测
→ Action Encoder + time-aligned action embeddings
→ Action-conditioned future prediction
→ success / value / risk heads
→ Policy 提出候选动作
→ WAM 预测动作后果
→ Planner 选择动作
→ 机器人执行并读取真实新观察
→ 闭环修正
```

无动作视频的辅助路线：

```text
(o_t, o_(t+1))
→ 推断 latent action z_t
→ 学习状态转移因素
→ 用少量 (z_t, a_t) 配对数据对齐真实动作空间
→ 接入 action-conditioned WAM
```

## 9. 今日综合判断

依据各小节回答直接完成终测，不重复询问相同问题。

1. 能准确复述 Day 9–14 的技术路线及每个节点的主要作用。
2. 能说明 DiT 不是完整生成系统，还需要 VAE 和 scheduler 等组件。
3. 能列出视频生成进入 WAM 所缺的动作、规划、闭环和安全接口。
4. 能选择时间对齐 action embedding，并说明动作—结果对应关系。
5. 能提出为未来视频增加 success/value/risk 评分。
6. 已理解因果流式，但需继续固定其与真实观察闭环的区别。
7. 已理解 latent action 的价值与能力边界；如何用少量带动作数据完成对齐由讲解补齐。

## 10. 今日 5 句话

1. 视频生成模型提供了 latent 时空表示、未来视觉预测和 Diffusion Transformer 框架，是 WAM 的世界预测底座。
2. 完整 WAM 还需要动作条件、可执行动作空间对齐、因果流式推理、真实闭环、规划评分接口和机器人数据评测。
3. 时间对齐的 action embedding 帮助模型学习 \((o_t,a_t)\rightarrow o_{t+1}\) 的动作后果关系。
4. WAM 的未来视频说明“会发生什么”，而 success/value/risk 说明“这个结果是否值得选择”。
5. Latent action 能利用无动作视频学习潜在状态转移因素，但仍需少量真实动作数据将其对齐到可执行动作空间。

## 11. 历史薄弱点复习结果

### 11.1 AdamW 解耦：部分通过

学习者记得 weight decay 与 Adam 的“自适应调整”分开，也知道两者都会影响最终参数，但尚未主动说出完整路径：

```text
Adam 梯度路径：
梯度 → 一阶/二阶矩估计 → 自适应缩放 → 参数更新

Weight decay 路径：
根据参数大小直接衰减参数
```

“解耦”表示 weight decay 不进入 Adam 的 moment 与 adaptive scaling 路径，不表示二者有一个不影响最终参数。

### 11.2 `from_pretrained()` 与 Scheduler：未通过

- `from_pretrained()` 不是 Python import，而是加载预训练配置和权重并实例化组件。
- Transformer 根据 noisy latent、timestep 和条件预测噪声或 velocity，不应只概括为“执行 Attention”。
- Scheduler 接收当前 \(x_t\)、时间步和模型预测，按采样公式计算 \(x_{t-1}\)。

## 12. 需要复习的薄弱点

1. **AdamW 的完整解耦对象**：必须同时说出一阶/二阶矩统计与自适应缩放。
2. **Transformer 与 Scheduler 分工**：前者作预测，后者按确定的采样规则更新 latent。
3. **因果流式与闭环**：自回归预测使用模型历史；闭环还会读取执行后的真实观察。
4. **Latent action 对齐**：潜变量不能直接执行，需要少量 \((z_t,a_t)\) 配对数据训练映射器并做控制验证。

## 13. 过关判断

Day 15 **基本过关**。视频生成到 WAM 的主路线、六个缺口和初步改造方案已经建立。下一阶段可以进入 latent action；同时继续高频复习 AdamW 解耦和 Scheduler 的职责。

