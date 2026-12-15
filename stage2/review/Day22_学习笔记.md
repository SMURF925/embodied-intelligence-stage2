# Day 22：四条 WAM 路线对比与复现判断

> 完成日期：2026-11-02  
> 主题：从误差、延迟、数据与算力出发选择 WAM 路线，并设计单卡最小实验

## 1. 今日目标

- 比较 Cascaded、Joint Diffusion、AR Action WM 和 WM-Augmented VLA。
- 理解每条路线的主要误差链和推理延迟来源。
- 使用加权决策表选择与自身算力和数据匹配的路线。
- 为单卡环境设计可验证的最小实验。

## 2. 四路线总览

| 路线 | 核心思想 | 主要优势 | 主要风险 | 小算力直觉 |
|---|---|---|---|---|
| Cascaded | 先生成未来/子目标，再转成动作 | 模块清晰、可复用视频模型 | 不可达未来、inverse 多解、误差传递 | 中等 |
| Joint Diffusion | 联合去噪未来状态与连续动作 | 动作—后果对齐直接 | 数据同步、损失平衡、成本与延迟 | 较难 |
| AR Action WM | 将图像、语言、状态和动作纳入序列生成 | next-token 范式统一、易 scaling | 量化误差、自回归累计 | 中等 |
| WM-Augmented VLA | Policy 控制，World Model 提供监督/规划/评价 | 可组合现有 VLA、部署灵活 | model bias、系统复杂度 | 可先做最小实验 |

## 3. Cascaded 的误差链

```text
未来生成误差
→ 子目标不准确或不可达
→ inverse dynamics 转换误差
→ 真实执行偏差
→ 新状态偏离训练分布
→ 下一轮未来预测进一步变差
```

近似记忆：

\[
E_{total}\approx E_{future}+E_{inverse}+E_{execution}
\]

它不是严格的独立误差加法，而是提醒存在多个接口，且误差可能相互放大。

学习者能准确识别三个环节：未来可能不可达；同一目标有多条实现路线，inverse model 可能选错；真实摩擦、机械误差和外部扰动会造成执行偏差。

在已有视频生成 checkpoint、单卡和少量机器人动作数据的条件下，Cascaded 比从头训练 Joint Diffusion 更自然。但仍需要当前状态、目标未来和真实动作的对齐数据，且视频子目标必须可达。

## 4. Joint Diffusion 的损失平衡

\[
\mathcal L
=\lambda_s\mathcal L_{state}
+\lambda_a\mathcal L_{action}
\]

若 \(\lambda_s\) 太大：

```text
状态/视频预测很好
→ 动作预测却不准确
```

若 \(\lambda_a\) 太大：

```text
动作训练误差较低
→ 世界预测分支退化
→ 无法提供有用的动作后果约束
```

其他风险包括视频、动作、本体状态与语言的严格同步要求，高维状态与动作联合处理的显存/计算成本，以及 Diffusion 多步去噪带来的闭环延迟。

## 5. AR Action WM 的误差

\[
p(y_{1:N}\mid x)
=\prod_{i=1}^{N}p(y_i\mid x,y_{<i})
\]

两类主要误差：

1. **Tokenization / Quantization 误差**：连续动作离散化后损失精度。
2. **自回归误差累积**：早期错误 token 成为后续生成条件，使后续分布持续偏移。

```text
早期 token 错误
→ 写入生成上下文
→ 改变后续条件分布
→ 后续 token 继续偏离
```

KV cache 会保存包含该错误的 K/V，但它不是误差传播的根因。即使重新计算，只要错误 token 仍在上下文中，误差仍会影响后续生成。KV cache 只减少历史表示的重复计算。

## 6. WM-Augmented VLA 与 Model Exploitation

Planner 可能按 World Model 的预测价值选动作：

\[
a^*=\arg\max_a\hat V_{WM}(h,a)
\]

如果 World Model 系统性高估某类现实中失败的动作，Planner 会主动搜索并选择这个被高估的区域，而不是把误差平均掉。这称为 model exploitation。

因此需要检查：

- 候选动作排序是否正确；
- 高价值区域是否校准；
- 分布外动作是否被过度高估；
- 模型不确定性是否可识别。

## 7. 推理延迟

```text
Cascaded：
未来生成 + 动作转换，至少两个阶段

Joint Diffusion：
每个 action chunk 通常需要多步去噪

AR：
逐 token 解码，可用 KV cache 减少历史重复计算

WM-Augmented：
若 World Model 只在训练使用，部署可接近原 VLA 延迟；
若在线搜索候选动作并 rollout，延迟明显上升
```

在线成本通常还取决于候选动作数、预测 horizon、每次 rollout 成本和生成步数。

学习者在低延迟约束下选择“World Model 仅训练时使用”，理由正确：部署时只运行 VLA Policy。

## 8. 加权决策表

设路线在指标 \(j\) 上的评分为 \(r_j\)，权重为 \(w_j\)：

\[
S=\sum_jw_jr_j,\qquad\sum_jw_j=1
\]

当前单卡场景的权重：

| 指标 | 权重 |
|---|---:|
| 单卡可行性 | 0.30 |
| 代码成熟度 | 0.20 |
| 数据可得性 | 0.20 |
| 低延迟 | 0.15 |
| WAM 主线相关度 | 0.15 |

评分与计算结果：

| 路线 | 单卡 | 代码 | 数据 | 延迟 | WAM 相关度 | 总分 |
|---|---:|---:|---:|---:|---:|---:|
| Cascaded | 3 | 3 | 3 | 2 | 4 | 3.00 |
| Joint Diffusion | 1 | 2 | 1 | 2 | 5 | 1.95 |
| AR Action WM | 2 | 3 | 2 | 3 | 4 | 2.65 |
| WM-Augmented VLA | 4 | 4 | 4 | 5 | 3 | 4.00 |

学习者四项计算全部正确，并选择 WM-Augmented VLA 作为当前初选。总分仅用于候选排序，仍需检查 checkpoint、数据、显存、硬件、代码完整性和许可证等硬约束。

## 9. 当前初选与硬约束

```text
当前初选：WM-Augmented VLA

原因：
单卡与数据要求相对友好；
可以复用现有 Policy；
World Model 可只在训练时提供监督；
部署延迟接近原始 VLA。
```

最大的硬约束是必须拥有严格时间对齐的连续轨迹：

\[
(o_t,l,a_t,o_{t+1})
\]

正确关系是：

```text
观察 o_t
→ 在 t 到 t+1 期间执行 a_t
→ 获得动作后的观察 o_(t+1)
```

如果动作、图像、传感器或控制时间戳错位，模型会把错误动作与状态变化绑定，学到虚假的因果关系。

## 10. 什么是未来预测监督

普通动作监督：

\[
(o_t,l)\rightarrow\hat a_t
\]

\[
\mathcal L_{action}=d(\hat a_t,a_t)
\]

未来预测监督：

\[
(o_t,a_t)\rightarrow\hat o_{t+1}
\]

\[
\mathcal L_{future}=d(\hat o_{t+1},o_{t+1})
\]

其中 \(o_{t+1}\) 是训练监督答案，不是部署时提前提供的输入条件。Future Head 最好输入 \(a_t\)，因为只给 \(o_t\) 时未来是一对多的，模型不知道接下来执行哪个动作。

同一个 \(a_t\) 在训练时可以承担两种角色：

- 对 Action Head，它是真实动作监督答案；
- 对 Future Head，它是预测动作后果的已知条件。

## 11. 单卡最小实验

为节省算力，不预测完整 RGB，而是预测下一观察的压缩 feature：

\[
z_{t+1}=E_{target}(o_{t+1})
\]

\[
\hat z_{t+1}=F(E(o_t,l),a_t)
\]

联合损失：

\[
\mathcal L
=\mathcal L_{action}
+\lambda\mathcal L_{future-feature}
\]

结构：

```text
当前观察和语言
→ 共享 Backbone
├── Action Head → 预测 a_t
└── Future Feature Head + 真实 a_t → 预测下一状态 feature
```

实验设计：

```text
基线组：
共享 Backbone + Action Head

实验组：
相同 Backbone + 相同 Action Head + 轻量 Future Feature Head
```

两组保持数据、backbone、训练步数和评测集一致。比较动作误差、任务成功率、新场景泛化和部署延迟。

部署时关闭 Future Head，只保留 Backbone 与 Action Head，因此推理延迟可以接近基线。未来预测 loss 会通过共享 backbone 迫使内部表示编码物体位置、空间关系、运动和动作后果，但 \(\lambda\) 过大也可能干扰动作任务。

## 12. 今日综合判断

根据分段回答完成终测，不重复已经覆盖的问题。

1. 能准确复述 Cascaded 的三个误差来源，并解释误差放大链。
2. 能说明 Joint state/action loss 失衡的两种退化情况。
3. 能解释 AR 的量化误差与自回归误差累积，并区分 KV cache 的作用。
4. 能解释 Planner 为什么会放大 World Model 的系统偏差。
5. 能区分训练期辅助 World Model 与在线 rollout 的延迟。
6. 能完成加权决策表并选择 WM-Augmented VLA 作为单卡初选。
7. 经详细讲解后能说明未来预测监督、时间对齐数据和最小实验结构。

## 13. 今日 5 句话

1. Cascaded 的误差会沿未来生成、inverse dynamics 和真实执行三个接口传递并可能相互放大。
2. Joint Diffusion 必须平衡状态预测与动作预测损失，同时承担高同步数据和多步去噪成本。
3. AR Action WM 同时面临连续动作量化误差与错误 token 写入后续上下文造成的自回归累积。
4. World Model 的系统偏差可能被 Planner 主动利用，因此候选排序、校准和分布外不确定性比平均预测误差更关键。
5. 单卡可以先在 VLA 上加入训练期 Future Feature Head，用时间对齐的 \((o_t,l,a_t,o_{t+1})\) 数据验证世界预测辅助监督是否改善 Policy。

## 14. 历史薄弱点复习结果

### 14.1 LAPA 三阶段监督：未通过

正确路线：

```text
阶段 1 Latent Action Quantization：
(o_t,o_(t+1)) → z_t
以真实 o_(t+1) 作为重建监督

阶段 2 Latent Pretraining：
(o_t,l) → z_t
以阶段 1 的 z_t 作为伪标签

阶段 3 Action Fine-tuning：
(o_t,l) → a_t
以真实机器人动作 a_t 作为监督
```

### 14.2 Loss Scaling：部分通过

学习者正确记得主要防止 FP16 underflow，但未完整说明 unscale 与 scale 过大的后果：

```text
小梯度 × scale
→ 避免 underflow 为 0
→ backward 后 unscale
→ 恢复真实梯度尺度再更新参数

scale 太大
→ 可能 overflow 成 inf
→ 后续产生 NaN
```

## 15. 需要复习的薄弱点

1. **LAPA 三阶段监督变化**：真实下一帧重建监督 → latent code 伪标签 → 真实动作标签。
2. **Loss Scaling 完整链路**：主要防 underflow；unscale 恢复真实梯度；scale 太大可能 overflow/NaN。
3. **未来预测监督的数据接口**：\(o_{t+1}\) 是答案，\(a_t\) 是动作条件，二者必须与 \(o_t\) 严格时间对齐。
4. **KV cache 不是误差根因**：自回归错误传播来自错误 token 成为后续上下文。

## 16. 过关判断

Day 22 **基本过关**。已经能依据误差、延迟、数据和算力选择路线，并形成 WM-Augmented VLA 的单卡最小实验。历史复习中 LAPA 三阶段遗忘，Loss Scaling 仅部分通过，两项恢复为高频复习。

