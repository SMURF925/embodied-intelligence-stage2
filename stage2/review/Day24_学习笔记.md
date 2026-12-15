# Day 24：π 系列时间线——从连续控制到可引导与经验学习

> 完成日期：2026-11-04  
> 主题：理解 π0、π0-FAST、π0.5、π*0.6 和 π0.7 分别解决什么问题，以及它们与 WAM 的关系边界

## 1. 今日目标

- 不把 π 系列误解成只修改数字的软件版本。
- 理解 π0-FAST 的动作压缩流程与效率来源。
- 理解 π0.5 如何通过异构数据共同训练增强开放环境泛化。
- 掌握 π*0.6 如何利用部署经验、专家干预和 Advantage 改进策略。
- 理解 π0.7 的 Diverse Context Conditioning 及其与 WAM 的边界。

## 2. π 系列时间线

| 模型 | 主要问题 | 核心方法 | 主要输出或能力 |
|---|---|---|---|
| π0 | 通用、高频、灵巧的连续控制 | VLM + Flow Matching Action Expert | 连续 action chunk |
| π0-FAST | Flow 多步生成较慢，普通动作 token 粗糙或序列过长 | DCT + Quantization + BPE | AR compressed action tokens |
| π0.5 | 新环境、长任务和语义泛化 | 异构数据 co-training，高层子任务 + 低层动作 | 高层文本 subtask + 连续动作 |
| π*0.6 | 从部署成功、失败和专家纠正中提高 | RECAP、on-policy RL、Advantage Conditioning | 经经验与 RL 改进的 Policy |
| π0.7 | 零样本组合泛化和策略可引导 | Diverse Context Conditioning | 根据策略、子目标和质量上下文生成动作 |

五个演进关键词：

```text
π0          π0-FAST       π0.5        π*0.6        π0.7
连续控制  →  动作压缩  →  开放泛化  →  经验改进  →  策略引导
```

完整因果链：π0 建立连续动作控制底座；FAST 压缩动作并改用高效的自回归 token；π0.5 通过异构数据扩展新环境与长任务能力；π*0.6 从实际部署的成败和纠正中提高；π0.7 让同一个 Policy 接受多样上下文引导。

## 3. π0：连续控制底座

π0 使用的动作路径：

```text
视觉语言条件
+ 机器人本体状态
+ 带噪 action chunk
+ Flow 时间 τ
→ Action Expert
→ 速度场
→ 多步积分
→ 连续 action chunk
```

优势是能够表达连续、多模态的动作分布；代价是通常需要多次调用 Action Expert 完成积分。

## 4. π0-FAST：压缩动作语言

FAST 主要改变的是动作表示与生成方式，而不是简单替换 VLM backbone。

完整流程：

```text
连续 action chunk
→ 归一化
→ DCT
→ 量化
→ 低频系数优先排列
→ BPE 压缩
→ compressed action tokens
→ 自回归生成
```

### 4.1 DCT

DCT 将动作轨迹从时域转换到频域。平滑的机器人动作随时间变化较慢，因此主要信息通常集中在少量低频系数：

- 低频系数：整体位置、缓慢变化和主要趋势；
- 高频系数：快速变化、细节和抖动。

DCT 是更换表示坐标，不是天然删除时间信息。

### 4.2 Quantization

量化把连续 DCT 系数转换成离散编号，使其可以作为 token。它首次引入离散化精度损失，但换来了自回归 next-token 接口。

### 4.3 低频优先与 BPE

低频优先排列让动作主要结构先出现。BPE 将频繁共同出现的相邻符号组合合并为更大的 token，减少序列长度。

| 模型 | 动作表示 | 生成方式 | 主要权衡 |
|---|---|---|---|
| π0 | 连续 action chunk | Flow Matching 多步积分 | 连续、多模态，但多步计算 |
| π0-FAST | 压缩动作 token | AR next-token | 序列较短、接口简单，但有量化误差 |

## 5. π0.5：异构数据与开放环境泛化

π0.5 共同利用：

- 多机器人、多环境的动作数据；
- Web 图文数据；
- 视觉语言任务与 object detection 标注；
- 高层 subtask commands；
- 人类逐步语言指导。

Co-training 不等于把所有数据强行变成机器人轨迹。不同数据保留各自的监督形式，同时帮助学习共享的视觉、语言、任务和动作表示。

数据能力分工：

| 数据 | 主要作用 |
|---|---|
| 机器人轨迹 | 学习真实动作执行 |
| Web 图文 | 学习物体、场景和常识 |
| 视觉语言任务 | 建立视觉与语言联系 |
| Object Detection | 提升物体定位能力 |
| Subtask commands | 学习长任务分解 |
| 人类逐步指导 | 学习具体状态下下一步做什么 |

高低层输出的职责：

```text
高层文本 subtask
→ 任务规划、语义分解、长程方向

低层连续 action chunk
→ 机器人真正可以执行的关节或末端控制
```

Open-world generalization 表示对新环境、新物体和任务组合具有更强泛化能力，不代表可以解决任意任务。

## 6. π*0.6：从部署经验和纠正中学习

π*0.6 不只使用专家演示，还利用：

### Demonstrations

专家从头完成任务，展示高质量完整行为。

### On-policy autonomous rollouts

当前 Policy 自主执行产生的数据，包括成功、失败、犹豫、恢复和分布偏移。它最重要的价值是覆盖“当前 Policy 实际会进入的状态”，而不只是专家会进入的理想状态。

### Expert interventions

机器人即将失败或行为低效时，专家中途接管。它同时展示 Policy 原行为、需要纠正的原因以及更好的动作。

On-policy rollout 与 Self-Forcing 不同：前者是真实机器人按当前策略执行并收集经验；后者是生成模型在训练中使用自己的生成历史。

## 7. Advantage Conditioning

优势函数：

\[
A(s,a)=Q(s,a)-V(s)
\]

- \(Q(s,a)\)：在状态 \(s\) 执行动作 \(a\) 后的预期回报；
- \(V(s)\)：在状态 \(s\) 下按通常策略可获得的回报基线；
- \(A(s,a)\)：该动作相对通常水平好多少。

解释：

```text
A > 0：比基线更好，应提高倾向
A = 0：与基线大致相当
A < 0：比基线更差，应降低倾向
```

### 今日手算

给定：

\[
V(s)=0.65
\]

Policy 原动作：

\[
Q(s,a_{old})=0.35
\]

专家接管动作：

\[
Q(s,a_{expert})=0.90
\]

则：

\[
A(s,a_{old})=0.35-0.65=-0.30
\]

\[
A(s,a_{expert})=0.90-0.65=0.25
\]

因此策略应更偏向专家接管动作。

失败数据不等于模仿失败。通过回报、Advantage 和专家纠正等质量信号，模型可以学习哪些动作应该避免、哪些行为更值得提高概率。

## 8. π0.7：Diverse Context Conditioning

π0.7 的条件不只有任务语言，还可包含：

- strategy / manner context；
- task performance metadata；
- subgoal images；
- demonstrations；
- 失败或次优数据；
- non-robot data。

不同上下文的作用：

| 上下文 | 作用 |
|---|---|
| Strategy | 指定采用哪种策略 |
| Manner | 指定轻柔、快速、谨慎等风格 |
| Performance metadata | 标记成功率、效率或行为质量 |
| Subgoal image | 给出希望中途达到的视觉状态 |
| Demonstration | 展示任务或动作方式 |

Subgoal image 是提供给 Policy 的条件，用于生成到达中间目标状态的动作；它不等于模型自己预测出的未来。

## 9. 与 WAM 的关系边界

```text
π0 / π0-FAST：
主要解决动作生成接口，属于 VLA Policy 路线。

π0.5：
加入高层语义分解和更广泛的世界知识，仍主要是 VLA Policy。

π*0.6：
利用真实执行结果和行为质量改进 Policy，具有 world-aware 特征。

π0.7：
使用子目标、策略和质量信息引导动作，是 WAM-adjacent Policy。
```

Joint WAM 需要显式联合建模动作与未来状态，例如：

\[
p(a_{t:t+H},s_{t+1:t+H}\mid h_t,l)
\]

π0.7 主要仍然直接输出动作，没有因为输入了 subgoal image 就自动成为显式 World Model 或 Joint WAM。

判断边界时应问：

> 模型是否显式预测在动作条件下，未来世界会变成什么样？

## 10. 历史复习结果

### Flow Matching 训练与推理

训练时数据集提供真实动作 \(A\)，所以可以与噪声 \(\epsilon\) 构造：

\[
A^\tau=\tau A+(1-\tau)\epsilon
\]

并计算目标速度：

\[
A-\epsilon
\]

推理时没有真实动作 \(A\)，必须从随机噪声开始，让 Action Expert 反复预测当前速度，按速度进行多步积分，最终得到 action chunk。

### AR 错误与 KV Cache

错误传播的根因是错误 token 成为后续生成条件，不是 KV cache 本身。清空 cache 后，如果仍使用同一个错误 token 重新计算，后续影响不会消失；KV cache 只负责减少重复计算。

## 11. 五句总结

1. π0 用 Flow Matching Action Expert 建立了通用连续动作控制底座。
2. π0-FAST 通过 DCT、量化和 BPE 把平滑动作压缩成更短的自回归动作 token。
3. π0.5 利用异构数据共同训练以及高低层任务分解，提高陌生环境和长任务泛化能力。
4. π*0.6 利用 on-policy 经验、专家接管和 Advantage Conditioning，从部署成败与纠正中改进 Policy。
5. π0.7 用多样上下文引导执行策略，属于 WAM-adjacent Policy，但不是显式联合生成未来状态和动作的 Joint WAM。

## 12. 当前薄弱点与复习安排

### 需要近期复习

- 五代演进链需要继续巩固为：连续控制 → 动作压缩 → 开放泛化 → 经验改进 → 策略引导。
- On-policy rollout 不只提供失败信息，还覆盖当前 Policy 实际到达的完整状态分布。
- π*0.6 的星号名称，以及 Advantage 相减时的基本计算准确性。

### 已通过，转为间隔复习

- Flow 训练时已知真实动作、推理时从噪声积分的区别。
- 自回归错误传播来自错误 token 进入上下文，而不是 KV cache。
- π0.7 输入未来子目标不等于自己预测未来，不能据此归为 Joint WAM。

## 13. 今日结论

完成情况：**基本过关**  
掌握最好：FAST 流程、π0.5 高低层分工、π0.7 与 Joint WAM 的边界。  
需要复习：五代演进链、On-policy 数据的完整价值、Advantage 手算。  
一句核心因果链：**连续控制 → 压缩动作 → 扩展开放环境 → 从部署经验改进 → 用多样上下文引导策略。**  
下次开始前要默写：五个演进关键词和 \(A(s,a)=Q(s,a)-V(s)\)。
