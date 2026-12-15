# Day 19：Genie / LAPA 与 Latent Action 小结

> 完成日期：2026-10-22  
> 主题：从无动作视频到真实机器人控制的统一方法论与失败诊断

## 1. 今日目标

- 用统一概率视角串联 latent action 提取、latent policy 预训练和真实动作微调。
- 比较 Genie 与 LAPA 的共同核心、最终目标和控制接口。
- 画出无动作视频转化为机器人控制信号的完整路线。
- 根据模型现象定位 codebook、无关变化、动作对齐和长时控制问题。

## 2. 三个概率模型

### 2.1 Latent Action 提取器

\[
q_\phi(z_t\mid o_t,o_{t+1})
\]

输入前后状态，输出最能解释帧间变化的 latent code。它在离线训练阶段利用已经发生的未来状态提取伪标签。

### 2.2 Latent Policy

\[
\pi_\theta(z_t\mid o_t,l)
\]

只输入当前观察和语言任务，预测应该产生哪类状态变化。监督目标是第一阶段生成的 \(z_t\)。

### 2.3 真实机器人 Policy

\[
\pi_{\theta'}(a_t\mid o_t,l)
\]

使用少量真实动作数据微调，输入当前观察和语言，输出具体机器人可以执行的动作。

三者不能含混地统称为“预测动作”：

| 模型 | 输入 | 输出 | 用途 |
|---|---|---|---|
| \(q_\phi\) | \(o_t,o_{t+1}\) | \(z_t\) | 从已有变化中提取伪标签 |
| \(\pi_\theta\) | \(o_t,l\) | \(z_t\) | 学习任务需要的潜在变化 |
| \(\pi_{\theta'}\) | \(o_t,l\) | \(a_t\) | 输出真实机器人动作 |

学习者能准确写出三组输入输出，也知道 \(q_\phi\) 不能部署为 Policy，因为决策时 \(o_{t+1}\) 尚未发生。

## 3. 监督信号如何变化

```text
阶段 1：
真实下一帧 o_(t+1) 提供重建监督
→ 从帧间变化中提取 z_t

阶段 2：
z_t 成为伪动作分类标签
→ 训练 π_θ(z_t | o_t,l)

阶段 3：
真实机器人动作 a_t 成为监督标签
→ 训练 π_θ'(a_t | o_t,l)
```

完整路线：

```text
无动作视频 (o_t,o_(t+1))
→ 编码帧间变化 h_t
→ VQ 得到离散 code z_t
→ z_t 作为伪动作标签
→ 用 (o_t,l) 预测 z_t
→ 少量 (o_t,l,a_t) 真实轨迹微调
→ 输出机器人动作 a_t
→ 在 closed loop 中执行和验证
```

## 4. Genie 与 LAPA

共同核心：都从无动作视频的帧间变化中学习离散 latent action：

\[
(o_t,o_{t+1})\rightarrow z_t
\]

最大差别是 latent action 的下游用途与最终接口：

| 维度 | Genie | LAPA |
|---|---|---|
| 主要目标 | 可交互生成环境 | 无动作标签 VLA 预训练与机器人控制 |
| Latent action 用途 | 条件化 Dynamics Model 生成未来 | 作为 Policy 预训练的伪动作标签 |
| 主要输出 | 下一时刻视觉状态 | 真实机器人动作 |
| 最终控制接口 | latent code | 具体机器人的动作空间 |
| 真实动作标签 | 核心路线不要求 | 最终 Action Fine-tuning 需要少量 |
| 主要风险 | code 没有真实物理含义 | latent-to-real 对齐和 embodiment gap |

简化记忆：

```text
Genie：选择 z_t → 想象世界未来
LAPA：(o_t,l) → z_t → 预训练 Policy → a_t
```

如果论文只让用户选择离散 code 控制游戏未来，却没有真实动作微调，它更接近 Genie。它可以声称具有 latent-action 可控生成能力，不能声称可以输出机器人可执行动作。

## 5. 为什么 Inverse Model 不能直接作为 Policy

Inverse model：

\[
q_\phi(z_t\mid o_t,o_{t+1})
\]

必须看到结果后才能反推 latent action。部署中的 Policy 必须在未来尚未发生时，仅根据当前观察和任务做决定：

\[
\pi(a_t\mid o_t,l)
\]

此外，两帧视觉变化可能由不同真实动作、外部干扰或相机运动造成，因此 inverse model 的输出也不等于唯一真实控制命令。

## 6. 失败模式与诊断

### 6.1 Codebook Collapse

现象：大量样本集中使用少数 code。

检查：code 频率、熵和 perplexity。

\[
H(z)=-\sum_kp_k\log p_k
\]

\[
\operatorname{Perplexity}=\exp(H)
\]

Perplexity 可近似理解为有效使用的 code 数。例如名义上有 128 个 code、perplexity 约为 2，说明实际表达能力接近只用了两个 code。

### 6.2 无关变化污染

现象：重建和 code 熵都很好，但 code 主要响应相机、背景或光照变化。

检查：

```text
相机固定、agent 移动
agent 固定、相机移动
同一动作、不同视角
```

### 6.3 动作歧义

现象：同一个视觉变化对应分散的真实控制命令。

检查和缓解：加入本体状态、关节信息、力/触觉、多视角，并统计每个 latent code 对应的真实动作分布。

### 6.4 Latent-to-real 对齐失败

现象：code 有清楚的视觉语义，但机器人轨迹误差大或任务失败。

检查：真实动作误差、末端轨迹误差、任务成功率、碰撞率和跨场景泛化。

### 6.5 长时误差累积

现象：单步动作成功率高，但长 horizon 任务经常失败。

检查：多步 rollout、成功率随 horizon 的变化和真实 closed-loop 控制评测。

学习者已能准确根据四种现象定位 collapse、无关变化污染、动作对齐失败和长时误差累积，并给出相应检查方法。

## 7. 评测 Latent Action 的完整顺序

```text
code 是否被充分使用？
→ 不同 code 是否产生不同未来？
→ 同一 code 是否稳定？
→ code 是否表示 agent 而非相机？
→ 是否能对齐真实动作？
→ 单步可用后，长时闭环是否仍成功？
```

最关键的最终验证不是重建误差，而是动作映射后在仿真或真实机器人中的 closed-loop 成功率、安全性和泛化能力。

## 8. 今日综合判断

根据分段回答完成终测，不重复已经覆盖的问题。

1. 能区分三个概率模型的条件变量、输出和训练阶段。
2. 能解释 inverse model 因依赖未来状态而不能直接部署为 Policy。
3. 能复述从真实未来状态、latent 伪标签到真实动作标签的监督变化。
4. 能比较 Genie 与 LAPA 的共同核心、最终目标与控制接口。
5. 能判断 latent-code 游戏交互系统只能声称可控生成，不能声称可执行机器人控制。
6. 能根据具体现象定位四类主要失败模式并给出检查实验。

## 9. 今日 5 句话

1. 无动作视频先通过 \(q_\phi(z_t\mid o_t,o_{t+1})\) 将帧间变化压缩成 latent-action 伪标签。
2. Latent Policy \(\pi_\theta(z_t\mid o_t,l)\) 在不看未来的条件下学习任务需要的状态变化。
3. LAPA 再用少量真实动作数据把模型微调为 \(\pi_{\theta'}(a_t\mid o_t,l)\)，最终输出具体机器人动作。
4. Genie 使用 latent code 控制世界模型生成未来，LAPA 使用 latent action 预训练机器人 Policy，二者最终接口不同。
5. Latent action 是否真正有用，最终要通过真实动作对齐、长时 closed-loop 成功率与安全评测验证。

## 10. 历史薄弱点复习结果

### 10.1 AdamW 解耦：部分通过

学习者记得 weight decay 与 Adam 自适应更新解耦，也知道两条路径都会改变最终参数，但仍未主动写出完整对象：

```text
Adam 梯度路径：
梯度 → 一阶矩/二阶矩估计 → 自适应缩放 → 参数更新

Weight decay 路径：
直接根据参数大小衰减参数
```

准确含义是 weight decay 不进入一阶矩、二阶矩统计和自适应缩放路径。

### 10.2 `from_pretrained()`：未通过

学习者误以为它会启动预训练。正确含义：

```text
读取已有模型配置
→ 实例化模型或组件
→ 加载已经训练好的权重
→ 必要时组装 Pipeline
→ 用于推理或继续微调
```

### 10.3 Transformer 与 Scheduler：通过

学习者已准确回答：Transformer 预测噪声或 velocity；Scheduler 根据当前 latent、时间步和模型预测计算 \(x_{t-1}\)。调整为低频间隔复习。

## 11. 需要复习的薄弱点

1. **AdamW 的完整术语**：必须明确一阶矩、二阶矩统计和自适应缩放，而不只说“自适应权重计算”。
2. **`from_pretrained()`**：加载已经预训练好的配置和权重，不会启动预训练。
3. **Perplexity 的边界**：有效 code 数较高不保证 code 表示真实 agent action。

## 12. 过关判断

Day 19 **基本过关**。Day 16–18 的 latent action 主线已经形成统一方法论，并能用于分析新论文和诊断失败现象。历史薄弱点中 `from_pretrained()` 再次答错，需高频复习；AdamW 仍需固定准确术语。

