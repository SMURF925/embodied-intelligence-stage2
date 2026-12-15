# Day 30：第二阶段总复盘与研究判断

> 完成日期：2026-11-11  
> 最终结果：9/10，Stage 2 通过

## 1. 第二阶段完整主线

```text
Transformer 与训练工程
→ 视频 Latent 与 Spacetime Tokens
→ 视频扩散生成
→ Causal / Action-Conditioned World Prediction
→ Latent Action
→ 真实机器人动作对齐
→ WAM：动作与未来实质耦合
→ Action Representation：Binning / FAST / Flow / Future State
→ Policy / Simulator / Planning / Augmentation
→ Baseline 选择、L1/L2 复现与消融验证
```

每个箭头的原因：

- 原始文本、图像和机器人状态格式不同，需要编码成 tokens 交给 Transformer。
- 原始视频过大，需要 3D VAE 压缩和时空切分降低 Attention 成本。
- 普通视频生成只保证视觉合理，不保证未来由指定动作造成。
- 大量视频没有动作标签，因此用 Latent Action 提取足以解释画面变化的控制因素。
- Latent Action 没有关节、坐标和力度语义，必须与真实动作对齐。
- 只预测未来或只输出动作都不足以形成完整控制型 WAM，需要动作—未来耦合、评估和闭环。
- 不同动作表征在精度、序列长度、延迟和跨 embodiment 能力之间取舍。
- 最终结论必须经过固定版本、有效输出、可重复评测和消融验证。

## 2. 五张核心图

### 图 1：Transformer Block

```text
输入 Tokens X
→ Norm
→ Q=XWQ, K=XWK, V=XWV
→ softmax(QKᵀ/√dₖ)V
→ Residual：X + Attention(X)
→ Norm
→ MLP
→ Residual
→ 新 Token 表示
→ Action / Future / Value Head
```

Attention 负责 token 间信息交换，MLP 负责逐 token 非线性加工；Residual 保留原信息与梯度捷径，Norm 稳定隐藏激活而非模型参数。

### 图 2：视频扩散

```text
像素视频
→ 3D VAE Encode
→ Video Latent [C,T,H,W]
→ 加噪
→ Spacetime Patch Embedding
→ Video Tokens
→ DiT 预测噪声或 Velocity
→ Scheduler 计算 zₜ₋₁
→ 反复去噪
→ Unpatchify
→ VAE Decode
→ 像素视频
```

DiT 是学习得到的预测网络；Scheduler 使用模型输出和采样公式推进时间步，不负责理解视频语义。

### 图 3：Genie/LAPA Latent Action

```text
阶段 1：(oₜ,oₜ₊₁) → zₜ
        (oₜ,zₜ) → ôₜ₊₁，与真实 oₜ₊₁ 比较

阶段 2：(oₜ,l) → ẑₜ
        监督答案为阶段 1 产生的 zₜ

阶段 3：(oₜ,l) → âₜ
        监督答案为真实机器人动作 aₜ
```

只有阶段 1 可以读取真实未来帧。阶段 2、3 模拟部署输入，不能偷看尚未发生的 (o_{t+1})。

### 图 4：WAM 四维坐标与路线

```text
Coupling：Cascaded / Joint / Staged / Policy-only
Generation：AR / Diffusion / Flow / Regression
Representation：Pixel / Token / Latent / Feature / Continuous Action
Usage：Policy / Simulator / Planning / Augmentation
```

```text
Cascaded：Future Generator → Inverse Dynamics → Action
Joint：共享模型联合生成 Future + Action
AR Action WM：历史 State/Action Tokens → Next Token
WM-Augmented VLA：Policy + Future Auxiliary/Planning Signal
```

Action Shuffle 破坏动作与未来的正确对应。打乱后性能明显下降，才支持“模型确实利用动作条件”；若几乎不变，模型可能忽略动作。

### 图 5：π 系列与动作表征

```text
π0：连续控制
→ π0-FAST：动作压缩
→ π0.5：开放泛化
→ π*0.6：经验改进
→ π0.7：策略引导
```

```text
Binning：连续动作离散分类，简单但有量化误差
FAST：DCT → Quantize → 低频优先 → BPE → AR Tokens
Flow：动作噪声 → 多步速度预测与积分 → Action Chunk
Future State：预测未来 → Controller / Inverse Dynamics → Action
```

## 3. 核心公式

### Attention

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

若 (N_q) 个 Query 查询 (N_k) 个 Key，Value 维度为 (d_v)：

\[
[N_q,N_k][N_k,d_v]=[N_q,d_v]
\]

输出数量由 Query 数决定，输出特征维度由 Value 决定。

### AR

\[
p(y_{1:N}\mid x)=\prod_{i=1}^{N}p(y_i\mid x,y_{<i})
\]

早期错误会进入后续条件并累积。

### World Model

\[
p(s_{t+1}\mid s_t,a_t)
\]

训练时真实 (s_{t+1}) 是监督答案；部署时不能读取，只能预测。

### Flow Matching

\[
A^\tau=\tau A+(1-\tau)\epsilon,
\qquad
u=\frac{dA^\tau}{d\tau}=A-\epsilon
\]

\[
A^{\tau+\Delta\tau}=A^\tau+\Delta\tau\,v_\theta
\]

必须区分“位移”与“新位置”：速度乘步长只是增量，还要加到当前动作状态。

### 联合损失与 Advantage

\[
\mathcal L=\lambda_s\mathcal L_{state}+\lambda_a\mathcal L_{action}
\]

\[
A(s,a)=Q(s,a)-V(s)
\]

Advantage 为正时提高动作倾向，为负时降低倾向。

## 4. 训练工程复盘

```text
混合精度：减少显存和带宽压力，利用低精度硬件吞吐
Loss Scaling：主要防 FP16 小梯度 underflow
梯度裁剪：防梯度爆炸和单次异常更新
DDP：每卡完整模型，All-reduce 同步并平均梯度
```

## 5. 研究判断（1000 字以内）

我认为可复现 WAM 的最小定义是：动作发生变化时，模型预测的未来必须产生与动作相符的变化；若用于控制，未来预测还应参与动作生成、评估或选择。仅同时存在 Action Head 和 Future Head 不足以证明耦合，应通过 Action Intervention、Action Shuffle、Future-Loss Ablation 或真实执行对比检验。

当前选择 Cosmos Policy + LIBERO。它以 Joint 方式建模 Action、Future State 与 Value，官方提供 checkpoint、配置、样例和评测入口，基础推理可从云端单卡开始，符合当前硬件和学习目标。暂不选择 Cascaded，是因为它增加不可达未来、inverse 多解和模块延迟；暂不选择 DreamZero，是因为多卡自托管成本较高；纯 AR Action WM 还面临动作量化和长时错误累积。

计划先在本机完成 L0 代码与配置审计，再在云端完成 L1 官方样例推理，最后做单任务、3 seeds、每个 10 episodes 的 L2。L1 要求动作无 NaN/inf、不全零、不恒定、不饱和、反归一化范围合理，并对不同 Observation 有响应；完整 L1-B 还要保存 Future Images 与 Value。L2 固定 commit、checkpoint、环境、任务和执行参数，保存成功率、显存、耗时与失败日志。固定版本重建两次仍阻塞，或超过时间、费用和显存上限时，切换 iVideoGPT action-conditioned 备选。

## 6. Final Test 评分

| 维度 | 得分 | 依据 |
|---|---:|---|
| 主线 | 2/2 | 能解释从视频压缩、动作条件到 WAM 复现的因果链 |
| 数学 | 1/2 | Attention 尺寸最终掌握；Euler 更新曾只算增量，需要提示 |
| 方法阅读 | 2/2 | 能找条件依赖、监督变化、Action Shuffle 与耦合证据 |
| 工程复现 | 2/2 | 补答后能区分混合精度、梯度裁剪、DDP 与 L1/L2 验收 |
| 研究判断 | 2/2 | 能结合硬件、代码、指标和 Stop Rule 选择 Cosmos 路线 |
| **总分** | **9/10** | **Stage 2 通过** |

## 7. 下一阶段第一个可执行实验

### 第一步：先建立可靠 Baseline

```text
Cosmos Policy 官方 checkpoint
→ L1-A Action
→ L1-B Action + Future + Value
→ L2-A：1 task × 1 seed × 10 episodes
→ L2-B：1 task × 3 seeds × 10 episodes
```

### 第二步：单变量 Future Feature 实验

研究问题：在固定小任务上，增加 Future Feature 监督是否提高闭环成功率？

固定：

- 基础 checkpoint 与数据划分；
- 任务、训练步数、batch、seed 和评测协议；
- Action Head、优化器和其他超参数。

只改变：

```text
Baseline：Action Loss
实验组：Action Loss + λ × Future Feature Loss
```

小 GPU 策略：冻结大部分 Backbone，仅训练共享 LoRA/Adapter、Action Head 和轻量 Future Head。Future Loss 必须能影响动作共享表示，否则仅训练一个独立预测头无法检验它是否改善控制。

指标：任务成功率、动作误差、Future Feature 误差、显存和延迟；使用 Future-Loss Ablation 检验因果贡献。

## 8. 需要继续复习的薄弱点

- Euler 更新：先算增量，再加到当前状态。
- World Model、Simulator 与完整控制型 WAM 的边界。
- Future Image 准但动作差时，要从耦合、动作接口/时间对齐、可执行性和 loss 平衡诊断。
- Model Exploitation：Planner 会主动寻找并放大 World Model 的乐观误差。
- Observation 改变而动作几乎不变，只能说明条件响应异常，不能直接断言动作—未来耦合失败。

## 9. 五句总结

1. Stage 2 的主线是把视频世界预测逐步升级为动作—未来实质耦合、可评估且可复现的 WAM。
2. Joint、Flow、Latent 和 Policy 分别属于耦合、生成、表示和用途，可以同时描述一个模型。
3. 模型拥有 Future Head 不等于动作受到未来约束，必须通过打乱、干预、消融或真实执行验证。
4. 当前最合适的路线是 Cosmos Policy + LIBERO，从 L0、L1 推进到固定协议的 L2，而不是从头训练大型模型。
5. 下一阶段应先跑通可靠 baseline，再用单变量 Future Feature Loss 实验检验未来监督能否改善控制。

