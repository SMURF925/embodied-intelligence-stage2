# Day 19：Genie / LAPA 与 Latent Action 小结

> 今日目标：把 Day 16-18 串成完整方法论，形成一张可以背诵、也可以用于分析新论文的 latent action 对比图。

## 1. 今天要回答的问题

```text
Genie 与 LAPA 使用 latent action 的目标有什么不同？
无动作视频怎样一步步转化成控制学习信号？
怎样判断 latent action 学得好不好？
这条路线最容易在哪些地方失败？
```

## 2. 今日资料

- Genie：https://arxiv.org/abs/2402.15391
- LAPA：https://arxiv.org/abs/2410.11758
- LAPA 项目页：https://latentactionpretraining.github.io/
- 本地复习：`stage2/daily/Day16_开始学习.md`
- 本地复习：`stage2/daily/Day17_开始学习.md`
- 本地复习：`stage2/daily/Day18_开始学习.md`

## 3. 共同核心

两者都利用了：

\[
(o_t,o_{t+1})\rightarrow z_t
\]

其中 `z_t` 是解释状态变化的离散 latent action。共同价值是把大量没有真实动作标签的视频变成可用于动作相关学习的数据。

但目标不同：

```text
Genie：用 latent action 控制生成式交互环境的未来。
LAPA：用 latent action 预训练 VLA，再用少量动作标签适配机器人控制。
```

## 4. 参考对比框架

| 维度 | Genie | LAPA |
|---|---|---|
| 主要目标 | 可交互生成环境 | 无动作标签 VLA 预训练 |
| 大规模数据 | 无动作标签互联网视频 | 无动作的人类或机器人视频 |
| latent action | 从帧间变化得到的离散 code | VQ-VAE 式离散状态变化 code |
| 主要预测 | 给定历史与 code 预测未来视频 tokens | 给定观察与语言预测 latent action，随后适配真实动作 |
| 真实动作标签 | 核心预训练不需要 | 预训练不需要，最终微调需要少量 |
| 最终控制接口 | latent code 控制生成环境 | 具体机器人的真实动作输出 |
| 主要风险 | code 不一定有真实物理含义 | latent-to-real action 对齐和 embodiment gap |

先遮住本表自行填写，再对照修改。

## 5. 从无动作视频到机器人动作的完整链

```text
无动作视频 (o_t,o_(t+1))
-> 编码帧间变化 h_t
-> VQ 得到离散 code z_t
-> 把 z_t 作为伪动作标签
-> 用 (o_t, language) 预测 z_t
-> 用少量 (o_t, language, a_t) 真实轨迹微调
-> 输出机器人动作 a_t
-> 在 closed loop 中执行和验证
```

其中任一步都可能失败：

| 风险 | 现象 | 检查方法 |
|---|---|---|
| codebook collapse | 大多数样本只用少数 code | code 频率、熵、perplexity |
| 无关变化污染 | code 对应相机或背景变化 | 固定视角测试、反事实生成 |
| 动作歧义 | 同一视觉变化对应多种控制 | 加入状态、本体信息、多模态传感 |
| 对齐失败 | latent 语义好但控制失败 | 真机/仿真成功率和轨迹误差 |
| 长时误差累积 | 单步合理、rollout 崩坏 | 多步闭环评测 |

## 6. 一个统一概率视角

Latent action 提取：

\[
q_\phi(z_t\mid o_t,o_{t+1})
\]

含义：看到变化前后，推断哪一个 latent code 最可能解释变化。

Latent policy 预训练：

\[
\pi_\theta(z_t\mid o_t,l)
\]

含义：只看当前观察和任务，预测应该产生哪类变化。

真实动作适配：

\[
\pi_{\theta'}(a_t\mid o_t,l)
\]

含义：使用少量真实动作监督，把预训练参数调整为具体机器人的控制策略。

这三个分布的条件不同，不能把它们都含混地称为“模型预测动作”。

## 7. 2 小时安排

### 0-30 分钟：闭卷画图

画 Genie 数据流和 LAPA 三阶段，之后再对照 Day16-18 修正。

### 30-60 分钟：填写对比表

先不看参考表，从训练数据、标签、输出、控制方式和局限五个维度比较。

### 60-90 分钟：概率视角

逐个解释 `q_phi`、`pi_theta(z)`、`pi_theta'(a)` 的输入和输出。

### 90-110 分钟：设计评测

为可重建、可控、可解释、可执行各写一个定量或定性指标。

### 110-120 分钟：历史复习

默写 AdamW 解耦；Transformer 与 Scheduler；streaming 与 closed loop。

## 8. 今日输出物

### 8.1 闭卷对比表

| 维度 | Genie | LAPA |
|---|---|---|
| 目标 |  |  |
| 数据 |  |  |
| 动作标签 |  |  |
| latent action 用法 |  |  |
| 最终控制方式 |  |  |
| 局限 |  |  |

### 8.2 Latent action 总图

```text
无动作视频
->
-> latent action
->
-> 少量真实动作数据
->
-> 机器人控制
```

### 8.3 150 字阶段总结

必须包含：无动作视频、帧间变化、离散 code、伪标签、真实动作微调、能力边界。

## 9. 今日自测

1. Genie 和 LAPA 的共同点与最大差别是什么？
2. 为什么阶段 1 的 inverse model 不能直接当机器人 policy？
3. `q_phi(z|o_t,o_(t+1))` 与 `pi_theta(z|o_t,l)` 有何区别？
4. 如何判断 latent code 只是重建捷径而非有用动作？
5. 从 latent action 到真实动作最关键的验证是什么？

## 10. 过关标准

- 能闭卷画出 Genie 与 LAPA 数据流。
- 能用表格比较二者至少五个维度。
- 能区分三个概率模型的条件和目标。
- 能提出 latent action 的评测与失败诊断方法。

