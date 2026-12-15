# Day 23：π0、Action Expert 与 Flow Matching

> 完成日期：2026-11-04  
> 主题：理解 VLA 动作生成结构、Action Chunk，以及 Flow Matching 从噪声生成连续动作的训练与推理过程

## 1. 今日目标

- 区分 Vision Encoder、VLM Backbone 和 Action Expert 的职责。
- 理解 Action Chunk 为什么能提高控制效率与动作协调性。
- 掌握 Flow Matching 的插值路径、目标速度、训练损失和推理更新。
- 比较直接回归、Flow Matching 与离散动作 Token 的主要权衡。
- 能用四维坐标准确描述 π0。

## 2. π0 的三部分结构

```text
图像/当前观察
→ Vision Encoder
→ visual embeddings/features
                 ┐
语言指令 ────────┤→ VLM Backbone → 视觉语言条件
                 ┘

视觉语言条件
+ 机器人本体状态
+ 带噪 action chunk
+ Flow 时间 τ
→ Action Expert
→ action chunk 的速度场
```

三部分职责：

- **Vision Encoder**：把像素观察转换成视觉特征或 embedding。它不一定像 VAE 一样生成可重建的压缩 latent。
- **VLM Backbone**：融合并理解视觉场景与语言任务。
- **Action Expert**：读取视觉语言条件、本体状态、带噪动作和 Flow 时间，预测动作生成所需的速度场。

语言模型输出的离散 token 不是连续机器人动作，但这不代表 token 永远不能控制机器人；建立动作 tokenizer 和连续动作解码器后也可以控制，只是会引入量化误差和自回归延迟。

## 3. Action Chunk

单步动作为：

\[
a_t\in\mathbb R^D
\]

长度为 \(H\) 的动作块为：

\[
A_t=[a_t,a_{t+1},\ldots,a_{t+H-1}]\in\mathbb R^{H\times D}
\]

例：\(H=8,D=7\)，则形状为 \([8,7]\)，共有：

\[
8\times7=56
\]

个连续数值。

Action Chunk 的价值：

- 一次生成多步动作，减少昂贵 VLA 的调用频率；
- 联合生成连续动作，有利于时间连续性和多关节协调；
- 避免每一步独立预测造成明显抖动。

主要风险是 chunk 太长会形成较长时间的开环执行。环境变化后，后半段动作可能不再适用。

Receding Horizon 的处理方式：

```text
生成 H 步
→ 只执行前 k 步（k < H）
→ 读取新的真实观察
→ 重新生成下一段动作
```

这样可以兼顾生成效率和闭环纠错。

## 4. Flow Matching 的训练路径

设真实 action chunk 为 \(A\)，随机噪声为：

\[
\epsilon\sim\mathcal N(0,I)
\]

随机采样 Flow 时间 \(\tau\in[0,1]\)，构造直线插值：

\[
A^\tau=\tau A+(1-\tau)\epsilon
\]

两个端点：

\[
A^0=\epsilon,\qquad A^1=A
\]

因此，\(\tau=0\) 表示随机噪声端，\(\tau=1\) 表示真实动作分布端。这里的 \(\tau\) 是动作生成进度，不是视频帧时间或机器人执行时刻。

对直线路径求导：

\[
\frac{dA^\tau}{d\tau}=A-\epsilon
\]

所以训练目标速度是：

\[
u=A-\epsilon
\]

Flow Matching 损失为：

\[
\mathcal L_{flow}
=\left\|
v_\theta(A^\tau,o,\tau)-(A-\epsilon)
\right\|^2
\]

其中 \(o\) 可概括视觉语言条件和机器人本体状态。

### 今日手算

给定：

\[
A=2,\quad\epsilon=-1,\quad\tau=0.25
\]

则：

\[
A^{0.25}=0.25\times2+0.75\times(-1)=-0.25
\]

\[
u=A-\epsilon=2-(-1)=3
\]

学习者计算正确，并理解直线路径的目标速度不随 \(\tau\) 改变。

## 5. Flow Matching 的推理

推理时没有真实动作 \(A\)，所以无法直接计算 \(A-\epsilon\)。模型只能从随机噪声开始，反复估计当前位置的速度，并进行数值积分：

\[
A^{\tau+\Delta\tau}
=A^\tau+\Delta\tau\,v_\theta(A^\tau,o,\tau)
\]

在理想例子中，若：

\[
A^0=-1,\quad v=3,\quad\Delta\tau=0.25
\]

则四次更新为：

```text
-1 → -0.25 → 0.5 → 1.25 → 2
```

训练与推理的区别：

```text
训练：
已知真实 A
→ 构造 A^τ
→ 用 A-ε 监督速度预测

推理：
不知道真实 A
→ 从随机噪声开始
→ 反复预测速度并积分
→ 得到最终 action chunk
```

若采用 10 个 Flow 积分步骤，通常约需调用 Action Expert 10 次。步骤更多通常能带来更精细的积分，但会增加计算量和闭环延迟。

## 6. 为什么不只使用 MSE 直接回归

同一场景可能存在多种合理动作。例如绕过障碍物时，向左绕和向右绕都可以成功。若两个动作分别为 \(-1\) 和 \(+1\)，普通 MSE 回归可能学习平均值：

\[
\frac{-1+1}{2}=0
\]

结果反而直行撞上障碍物。

Flow Matching 从不同随机噪声出发，并根据场景、当前位置与 \(\tau\) 预测速度。不同生成轨迹可以到达不同的合理动作模式，因此更适合表达复杂、连续、多模态的条件动作分布。

## 7. 三种动作生成方法

| 方法 | 动作表示 | 优点 | 主要代价 |
|---|---|---|---|
| 直接回归 | 连续动作 | 通常一次前向，延迟低 | 容易平均多个合理动作 |
| Flow Matching | 连续 action chunk | 可表达复杂、多模态动作分布 | 多步积分增加计算与延迟 |
| 动作 Token / AR | 离散动作 token | 可复用语言模型生成框架 | 量化误差与逐 token 延迟 |

Action Chunk 是输出组织形式，不是 Flow、Diffusion 或 AR 这样的生成方式。

## 8. π0 的四维定位

使用 Day 21 的分类坐标：

```text
耦合方式：Policy-only，不显式联合生成状态与动作
生成方式：Flow Matching
未来状态表示：无显式未来状态
用途：Policy，生成机器人可执行动作
```

π0 的 Action Expert 输出速度场，不代表机器人立即执行这个速度。速度场用于更新带噪 action chunk；经过多步积分得到的最终 action chunk 才交给机器人执行。

## 9. 历史薄弱点复习结果

### LAPA 三阶段

| 阶段 | 输入 | 输出 | 监督答案 |
|---|---|---|---|
| Latent Action 学习 | \(o_t,o_{t+1}\) | \(z_t\) | 用 \(z_t\) 重建/预测真实 \(o_{t+1}\) |
| Latent Policy 预训练 | \(o_t,l\) | \(\hat z_t\) | 第一阶段生成的伪标签 \(z_t\) |
| 真实动作微调 | \(o_t,l\) | \(\hat a_t\) | 真实动作 \(a_t\) |

只有第一阶段可以读取 \(o_{t+1}\) 来反推变化。第二、三阶段都不能把未来观察作为输入。

### Loss Scaling

```text
放大 loss
→ 反向传播得到放大的梯度，避免小梯度 underflow
→ unscale 梯度
→ 恢复真实梯度大小
→ 梯度裁剪与优化器更新
```

unscale 恢复的是 gradient，不是 loss。scale 太大可能造成 overflow、`inf/NaN`，并使该次更新被跳过。

## 10. 五句总结

1. π0 使用视觉语言条件、本体状态、带噪 action chunk 和 Flow 时间，让 Action Expert 预测动作生成的速度场。
2. Action Chunk 一次生成多步连续动作，可减少 VLA 调用并改善时间连续性，但需要 Receding Horizon 降低长期开环风险。
3. Flow Matching 训练时在噪声和真实动作之间插值，并监督模型预测速度 \(A-\epsilon\)。
4. 推理时不知道真实动作，因此必须从噪声开始，反复预测速度并积分得到最终 action chunk。
5. Flow 的核心优势是表达连续、多模态动作分布，代价是多步模型调用带来的计算量和延迟。

## 11. 当前薄弱点与复习安排

### 需要近期复习

- π0 四维坐标：Action Chunk 不是 Generation；π0 的 Generation 是 Flow Matching。
- 训练时可用真实 \(A\) 构造监督速度；推理时没有 \(A\)，只能通过模型积分生成。
- Vision Encoder 输出视觉特征，不应默认等同于 VAE 的可重建 latent 压缩。

### 调整为间隔复习

- LAPA 三阶段：复测后已能正确说出阶段②不能看 \(o_{t+1}\)，监督来自阶段①的 \(z_t\)。
- Loss Scaling：复测后已能正确说出 unscale 恢复梯度，并在裁剪和优化器更新前执行。

## 12. 今日结论

完成情况：**基本过关**  
掌握最好：Action Chunk、Flow 插值手算、Euler 更新、Flow 的多模态优势。  
需要复习：π0 四维分类，以及 Flow 训练监督与推理积分的区别。  
一句核心因果链：**真实动作构造速度监督 → Action Expert 学习条件速度场 → 推理从噪声反复积分 → 得到连续 action chunk → Receding Horizon 接入真实闭环。**  
下次开始前要默写：\(A^\tau=\tau A+(1-\tau)\epsilon\)、\(u=A-\epsilon\) 和 π0 四维坐标。
