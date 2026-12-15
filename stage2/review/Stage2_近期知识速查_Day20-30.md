# Stage 2 近期知识速查：Day 20–30

> 用途：随时快速回忆 WAM、π0、π 系列、动作表征、Joint Video-Action 与 Causal Simulator。先看粗体结论，再看公式与流程。

## 1. 十一天知识地图

| Day | 核心问题 | 一句话答案 |
|---|---|---|
| 20 | WAM 是什么 | 同时考虑可执行动作及动作后果，并能用于选择、控制或闭环修正 |
| 21 | 怎样分类 WAM | 用 `(Coupling, Generation, Representation, Usage)` 四个维度 |
| 22 | 怎样选路线 | 比较 Cascaded、Joint Diffusion、AR Action WM、WM-Augmented VLA 的误差、延迟、数据与算力 |
| 23 | π0 怎样生成动作 | Action Expert 用 Flow Matching 从噪声积分出连续 action chunk |
| 24 | π 系列怎样演进 | 连续控制 → 动作压缩 → 开放泛化 → 经验改进 → 策略引导 |
| 25 | 动作怎样表示 | Binning、FAST、Flow、Future-State 各有适用条件，WAM 常用混合表示 |
| 26 | 视频和动作怎样联合生成 | Cosmos 用多模态 Latent Frames；DreamZero 用 AR Chunks + Joint Flow |
| 27 | Simulator 与 Policy 怎样区分 | 动作是输入条件则主要模拟后果；模型生成动作才可直接作为 Policy |
| 28 | 怎样确定复现 baseline | 先过硬约束，再评分，定义 L1/L2 验收和 Stop Rule |
| 29 | 怎样执行 baseline 复现 | 冻结版本，依次验证环境、L1、L2、日志、排错和停止条件 |
| 30 | 怎样完成研究判断 | 用主线、公式、证据边界和个人约束形成可证伪的实验选择 |

## 2. WAM 最小定义

```text
历史观察 h_t + 语言任务 l
→ 提出或生成动作 a
→ 预测动作导致的未来状态
→ 评估动作后果
→ 执行动作
→ 获得真实新观察
→ 闭环修正
```

只输出动作通常是 Policy/VLA；只预测未来通常是 World Model；二者形成实质动作—后果耦合，才接近 WAM。

## 3. 四维分类坐标

```text
(Coupling, Generation, Representation, Usage)
```

- Coupling：Cascaded / Joint / Staged / Policy-only。
- Generation：AR / Diffusion / Flow / Regression / Classification。
- Representation：Pixel / Token / Latent / Feature / Geometry / No explicit future state。
- Usage：Policy / Simulator / Augmentation。

易错：Transformer 是网络架构，不是 Generation；Action Chunk 是输出组织形式，不是 Generation。

## 4. 四条 WAM 路线

| 路线 | 优点 | 主要风险 |
|---|---|---|
| Cascaded | 模块清晰，可复用视频模型 | 不可达未来、inverse 多解、接口误差 |
| Joint Diffusion | 状态与动作直接共同生成 | 数据同步、损失平衡、计算和延迟 |
| AR Action WM | 统一 next-token 范式 | 量化误差、自回归错误累积 |
| WM-Augmented VLA | 可复用现有 Policy，部署灵活 | World Model bias、在线规划成本 |

单卡最小实验通常可从 WM-Augmented VLA 或 OpenVLA baseline 开始。

## 5. 未来预测监督

动作监督：

\[
(o_t,l)\rightarrow\hat a_t
\]

未来监督：

\[
(o_t,a_t)\rightarrow\hat z_{t+1}
\]

监督目标：

\[
z_{t+1}=E_{target}(o_{t+1})
\]

联合损失：

\[
\mathcal L=\mathcal L_{action}+\lambda\mathcal L_{future}
\]

角色要记清：`a_t` 是 Future Head 的动作条件；`o_(t+1)` 是训练监督答案，不是部署时可偷看的输入。

## 6. π0 与 Flow Matching

输入：视觉语言条件、本体状态、带噪 action chunk、Flow 时间 \(\tau\)。

训练插值：

\[
A^\tau=\tau A+(1-\tau)\epsilon
\]

目标速度：

\[
u=A-\epsilon
\]

损失：

\[
\mathcal L_{flow}=\|v_\theta-(A-\epsilon)\|^2
\]

推理更新：

\[
A^{\tau+\Delta\tau}=A^\tau+\Delta\tau\,v_\theta
\]

训练知道真实动作 \(A\)，所以能计算目标速度；推理不知道 \(A\)，只能从噪声反复积分。

π0 四维定位：

```text
(Policy-only, Flow, no explicit future state, Policy)
```

## 7. Action Chunk 与闭环

\[
A_t\in\mathbb R^{H\times D}
\]

Action Chunk 减少大模型调用并改善多步协调；太长会造成开环风险。

Receding Horizon：生成 \(H\) 步，只执行前 \(k<H\) 步，读取真实新观察后重新规划。

## 8. π 系列时间线

```text
π0：连续控制
→ π0-FAST：动作压缩
→ π0.5：开放泛化
→ π*0.6：经验改进
→ π0.7：策略引导
```

- π0：VLM + Flow Action Expert。
- FAST：归一化 → DCT → 量化 → 低频优先 → BPE。
- π0.5：异构 co-training，高层文本 subtask + 低层连续动作。
- π*0.6：Demonstration + on-policy rollout + expert intervention + Advantage。
- π0.7：Strategy、manner、performance metadata、subgoal image 等 Diverse Context Conditioning。

π0.7 是 WAM-adjacent Policy，不是显式 Joint WAM，因为它仍不显式联合生成动作和未来状态。

## 9. Advantage

\[
A(s,a)=Q(s,a)-V(s)
\]

- \(A>0\)：动作优于基线，提高倾向。
- \(A<0\)：动作差于基线，降低倾向。
- 失败数据有质量信号时用于学习避免失败，不等于模仿失败。

On-policy rollout 不只包含失败，而是覆盖当前 Policy 实际会进入的成功、失败、犹豫和恢复状态。

## 10. 四种动作表征

### OpenVLA Binning

\[
\Delta=\frac{a_{max}-a_{min}}{256}
\]

\[
k=\operatorname{clip}\left(\left\lfloor\frac{a-a_{min}}\Delta\right\rfloor,0,255\right)
\]

中心解码最大误差约为 \(\Delta/2\)。适合低成本开源 baseline。

### FAST

```text
Action Chunk → Normalize → DCT → Quantize
→ Low-frequency-first → BPE → AR Tokens
```

DCT 利用时间平滑性；BPE 利用离散模式重复。适合 LLM/AR scaling。

### Flow

连续速度场 MSE，多步积分生成整个 chunk。适合高频、灵巧、连续控制。

### Future-State mediated

```text
当前状态 → Future Image/Latent/Flow/Keypoints
→ Inverse Dynamics / Controller → 真实动作
```

适合利用无动作视频和跨 embodiment 视觉变化先验，但必须补动作对齐、可达性与闭环控制。

## 11. GR-2

```text
互联网视频预训练
→ 学视觉 dynamics 先验

机器人轨迹联合微调
→ 共享视频模型
├── Future Image Head
└── cVAE Continuous Action Head
```

联合训练不等于动作分支一定实质依赖预测未来；必须用消融实验验证 future loss 是否改善控制。

## 12. 混合 WAM 模板

```text
当前真实观察 + 任务
→ World Model
→ Future Video Latent / Feature
→ Continuous Action Head（Flow/cVAE）
→ Action Chunk
→ 执行前 k 步
→ 新的真实观察
→ 重新规划
```

世界状态与机器人动作语义不同，常用不同表示：未来用 video latent，动作使用 Flow/cVAE/FAST。

## 13. 快速路线选择

```text
单卡开源 baseline → OpenVLA Binning
LLM next-token scaling → FAST
高频连续灵巧控制 → Flow
无动作视频 / 跨 embodiment → Future-State
高性能 WAM → Future Latent + Continuous Action Head
```

## 14. 三十秒自检

1. 我能否说出 WAM 的动作—未来—评估—执行—反馈闭环？
2. 我能否区分架构、生成方式、表示和用途？
3. 我能否写出 Flow 插值和目标速度？
4. 我能否闭卷说出 π 系列五个关键词？
5. 我能否根据需求选择 Binning、FAST、Flow 或 Future-State？

## 15. Cosmos Policy 与 DreamZero

### Cosmos Policy

```text
当前状态 Latent Frames
→ Action Frames
→ Future-State Frames
→ Value Frames
→ 同一个视频 DiT / Latent Diffusion
```

三种条件分布：

\[
p(a,s',V\mid s),\quad
p(s',V\mid s,a),\quad
p(V\mid s,a,s')
\]

四维分类：

```text
(Joint,
 Latent Diffusion + group Parallel/AR,
 multimodal Latent Frames,
 Policy/World Model/Value/Planning)
```

### DreamZero

\[
x=[z,a]
\]

\[
x^\tau=\tau x+(1-\tau)\epsilon,qquad u=x-\epsilon
\]

```text
Chunk 间：Autoregressive
Chunk 内：Joint Flow Matching
表示：Video Latent + Continuous Action
用途：Joint WAM Policy
```

### 对齐验证

```text
Action Intervention：固定状态，改变动作，看未来是否相应改变
Action Shuffle：打乱动作—未来配对，看性能是否下降
Future-Loss Ablation：移除未来 loss，看控制是否下降
Real Execution：预测未来与真实执行后观察比较
```

共享 Backbone 或联合 loss 不自动证明动作与未来语义对齐。

### 当前复现顺序

```text
小张量机制
→ 云端 Cosmos checkpoint
→ 资源充足时再微调
```

## 16. iVideoGPT、Vid2World 与 WorldVLA

| 模型 | Coupling | Generation | Representation | Usage |
|---|---|---|---|---|
| iVideoGPT | Action-conditioned | AR next-token | 压缩 Video Tokens + Action/Reward Tokens | Simulator / World Model；支持 Planning/MBRL |
| Vid2World | Action-conditioned | Causal Rollout + Diffusion | Continuous Video Latents | Interactive Simulator |
| WorldVLA | Joint | Unified AR；动作特殊 Mask | Image Tokens + Action Tokens | Joint Action World Model / Policy |

### iVideoGPT 压缩

```text
Context Tokens：静态场景和外观
Future Dynamic Tokens：相对 Context 的变化
```

一次 Context 成本加每帧动态成本：

\[
N= N_{context}+T\times N_{dynamic}
\]

### Vid2World Action Guidance

\[
\epsilon_{guided}
=\epsilon_{uncond}
+s(\epsilon_{cond}-\epsilon_{uncond})
\]

预测 \(o_t\) 时注入导致它发生的 \(a_{t-1}\)。Scale 太大会损害真实性和稳定性。

### WorldVLA Action Mask

```text
普通 AR：p(a_i | text, image, a_<i)
特殊 Mask：p(a_i | text, image)
```

减少动作错误传播并允许并行，但削弱动作 token 间的显式依赖。

### AR 与 Diffusion 延迟

\[
T_{AR}\approx N_{serial-token}t_{decode}
\]

\[
T_{diff}\approx N_{step}t_{denoise}
\]

必须在同一硬件、输出长度与质量要求下实测，不能断言 AR 一定更快。

## 17. Baseline 复现决策

```text
L0：定位代码、数据、checkpoint 与评测入口
L1：官方 checkpoint + 官方样例 → 有效输出
L2：固定协议 → 可重复指标
L3：按论文设置训练 → 接近论文结果
```

当前主方案：

```text
Cosmos Policy
→ 本机 L0
→ 云端单卡 L1
→ LIBERO 小规模 L2
```

备选：iVideoGPT 64×64 `act-cond` checkpoint。

决策顺序：

```text
硬约束
→ 加权评分
→ 最小验收
→ 固定评测协议
→ Stop Rule / 切换备选
```

L1 有效输出必须检查：shape、dtype、NaN/inf、全零/恒定/饱和、反归一化范围、输入响应和配置匹配。

## 18. Cosmos 执行计划

```text
冻结 commit 与官方文档
→ 环境烟雾测试
→ L1-A 动作样例
→ L1-B Action + Future + Value
→ L2-A 单 seed 预检
→ L2-B 三 seed 小规模评测
→ 失败分类与 Stop Rule
```

### 烟雾测试边界

Python、PyTorch、`cosmos_policy`、CUDA 和 GPU 型号都正常，只能证明基础环境可用；checkpoint、配置、Dataset Statistics、输入和反归一化仍要在 L1 中验证。

### L1 有效性

```text
Shape/Dtype 正确
+ 无 NaN/inf
+ 不全零、不恒定、不饱和
+ 反归一化范围合理
+ 对不同 Observation 有响应
+ 固定 seed 可复跑
```

完整 L1-B 还要保存 future primary/wrist images 和 value。

### L2 协议

```text
1 个任务
× seeds [42,43,44]
× 每个 10 episodes
= 30 episodes
```

成功率必须与 checkpoint、环境版本、任务、seed、episode、Action Chunk 和 open-loop steps 一起报告。

### 排错顺序

```text
版本/路径 → 环境 → 输入 → 归一化 → 模型配置 → 性能参数
```

一次只改一个变量；CUDA 计时需要同步；Stop Rule 的时间和费用上限必须在租用云端前填写。

## 19. Stage 2 最终判断

```text
最小 WAM 证据：改变动作 → 未来按动作发生对应变化
强控制证据：未来预测能改善动作生成、评估或选择
验证工具：Action Intervention / Action Shuffle / Future-Loss Ablation / Real Execution
```

当前路线：

```text
Cosmos Policy + LIBERO
→ L0
→ L1-A / L1-B
→ 1 task × 3 seeds × 10 episodes 的 L2
→ 轻量 Future Feature Loss 单变量实验
```

三个诊断反例：Future 准不代表动作可执行；Joint Heads 不代表实质耦合；Planner 可能放大 World Model 的乐观误差。
