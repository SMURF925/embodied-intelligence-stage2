# Stage 2 错题集

> 使用方法：优先复习 A 区；答对三次后移入 B 区间隔复习。每题先遮住答案口述，再对照“标准答案”和“易错原因”。

## A. 当前常错与近期薄弱点

### A1. π 系列五代分别解决什么

**题目：** 闭卷写出 π0 → π0-FAST → π0.5 → π*0.6 → π0.7 的五个关键词。

**标准答案：**

```text
连续控制 → 动作压缩 → 开放泛化 → 经验改进 → 策略引导
```

**易错原因：** 容易把 π*0.6 只记成“专家指导”，忽略它还利用 on-policy 成败经验和 Advantage；容易把 π0.7 记成模糊的“策略提高”，没有抓住“多样上下文引导”。

---

### A2. Binning 的 index 与量化误差

**题目：** 范围 \([-2,2]\)，256 bins，求 \(\Delta\)、\(a=0\) 的 bin 和中心解码最大误差。

**标准答案：**

\[
\Delta=4/256=0.015625
\]

\[
k=\lfloor(0+2)/0.015625\rfloor=128
\]

\[
e_{max}\approx\Delta/2=0.0078125
\]

**易错原因：** 把数值 0 误认为第 0/第 1 个 bin；把完整 bin 宽误认为中心解码最大误差。

---

### A3. 混合 WAM 的闭环

**题目：** 补全：当前观察 → 未来状态表示 → ______ → action chunk → 执行前 k 步 → ______ → 重新规划。

**标准答案：**

```text
当前观察
→ Future-State / World Model
→ 连续 Action Head（Flow/cVAE）
→ Action Chunk
→ 执行前 k 步
→ 读取新的真实观察
→ 重新规划
```

**易错原因：** 容易停在 future state，忘记未来图像或 latent 不是机器人可执行动作，必须经过 Action Head / Controller。

---

### A4. GR-2 双分支是否自动形成强耦合

**题目：** GR-2 同时输出未来图像与动作，是否已经证明动作依赖未来预测？

**标准答案：** 没有。共享 Backbone 和联合损失不保证 Action Head 显式使用预测未来。应移除 future loss、破坏未来分支或比较纯动作基线，观察控制性能。

**易错原因：** 把“同时输出”“联合训练”和“存在实质动作—未来因果耦合”当成同一件事。

---

### A5. DCT 与 BPE 分别利用什么冗余

**题目：** FAST 中 DCT 和 BPE 分别负责什么？

**标准答案：** DCT 利用动作在**时间维度**上的平滑性和相关性，把信息集中到低频；BPE 利用量化后离散符号组合的统计重复，合并常见模式、缩短 token。

**易错原因：** 曾把时间维度口误成视觉维度；误以为 DCT 自己必然减少系数数量。

---

### A6. Flow 的训练目标

**题目：** Flow Action Expert 只预测速度方向吗？

**标准答案：** 不是。它预测速度向量的方向和大小，目标为 \(A-\epsilon\)，损失为速度向量 MSE：

\[
\|v_\theta-(A-\epsilon)\|^2
\]

**易错原因：** 用口语“方向”概括过度，漏掉速度大小与回归损失。

---

### A7. π0 四维分类

**题目：** 用 `(Coupling, Generation, Representation, Usage)` 描述 π0。

**标准答案：**

```text
(Policy-only, Flow, no explicit future state, Policy)
```

**易错原因：** 把 Action Chunk 当作 Generation，或因 VLM 与 Action Expert 共同训练就写成 Joint WAM。

---

### A8. On-policy rollout 的价值

**题目：** On-policy 数据是否只是失败数据？

**标准答案：** 不是。它覆盖当前 Policy 在真实部署中实际进入的成功、失败、犹豫、恢复和分布外状态，弥补专家演示只覆盖理想状态的不足。

**易错原因：** 只记住失败案例，忽略“当前策略状态分布”才是核心价值。

---

### A9. Cosmos Policy 与 DreamZero 的四维分类

**题目：** 分别写出两者的 `(Coupling, Generation, Representation, Usage)`。

**标准答案：**

```text
Cosmos Policy：
(Joint,
 Latent Diffusion + 模态组 Parallel/AR,
 多模态 Latent Frames,
 Policy/World Model/Value/Planning)

DreamZero：
(Joint,
 Chunk 间 AR + Chunk 内 Flow,
 Video Latent + Continuous Action,
 Joint WAM Policy)
```

**易错原因：** 容易漏掉 Cosmos 的 World Model 与 Planning 用途；容易因为 DreamZero 预测视频，就把主要 Usage 写成独立 World Model。

---

### A10. Joint 是否自动保证语义对齐

**题目：** 共享 DiT 或 Joint Flow 是否已经证明动作与未来正确对齐？

**标准答案：** 没有。应使用 Action Intervention、Action Shuffle、Future-Loss Ablation 和真实执行一致性测试。共享参数和联合 loss 可能只让两个分支分别拟合标签。

**易错原因：** 把“放入同一个网络”误当成“动作因果地影响预测未来”。

---

### A11. Action-conditioned Simulator 的四维分类

**题目：** 一个模型读取外部动作，用 Causal Diffusion 预测未来视频，应怎样分类？

**标准答案：**

```text
Coupling：Action-conditioned
Generation：Causal Rollout + Diffusion
Representation：Continuous Video Latents
Usage：Interactive Simulator / World Model
```

**易错原因：** 把 `World Model` 填入 Coupling；把连续 video latents 写成多模态 tokens；因为模型预测未来就误认为它会提出动作。

---

### A12. Context 压缩的 Token 手算

**题目：** Context 200 tokens，5 个未来帧各 30 dynamic tokens，总数多少？

**标准答案：**

\[
200+5\times30=350
\]

**易错原因：** 漏算一个未来帧，或忘记一次 Context 成本。压缩的是未来帧重复的静态视觉冗余。

---

### A13. Simulator、Planning 与 Policy

**题目：** iVideoGPT 可用于 Planning，是否说明它本身就是 Planner 或 Policy？

**标准答案：** 不说明。它以外部动作作为条件预测未来和 reward，主要是 Simulator / World Model。外部动作提议器和 Planner 可以利用它比较候选；直接 Policy 必须能提出可执行动作。

**易错原因：** 把“可被用于某用途”和“模型自身的部署角色”混为一谈。

---

### A14. L0–L3 的验收证据

**题目：** 四个复现层级分别用什么证据验收？

**标准答案：** L0 定位并解释代码入口；L1 checkpoint 对官方样例产生有效输出；L2 固定协议得到可重复指标；L3 按论文设置训练并接近报告结果。

**易错原因：** 只会背“代码理解、样例推理、小规模评测、训练复现”，但没有给出可观察的通过标准。

---

### A15. Shape 正确是否等于 L1 通过

**题目：** Action Chunk shape 正确但全零，能否通过 L1？

**标准答案：** 不能。还要检查 NaN/inf、全零/恒定/饱和、反归一化范围、输入变化响应、checkpoint/config/statistics 匹配与固定 seed 可复现性。

**易错原因：** 把“代码运行无报错”当成“模型输出有效”。

---

### A16. Action-Free Checkpoint

**题目：** `act-free` checkpoint 能否验收 action-conditioned rollout？

**标准答案：** 不能。训练时没有动作条件，接口即使接受动作张量，也不能证明未来会正确响应动作。必须使用明确的 `act-cond` checkpoint。

**易错原因：** 只看模型名字和输入接口，没有核对训练条件。

---

### A17. 为什么评测配置必须完整

**题目：** 为什么不能只报告“成功率 80%”？

**标准答案：** checkpoint、环境版本、任务、seed、episode 数、Action Chunk 和 open-loop steps 都会影响结果；不记录就无法复现、比较或定位差异。

**易错原因：** 把指标数字与产生它的评测协议分离。

---

### A18. 环境烟雾测试是否等于 L1 通过

**题目：** Python、PyTorch、`cosmos_policy` 和 CUDA 都正常，是否说明 L1 已通过？

**标准答案：** 不能。烟雾测试只证明基础环境可用，仍不能排除 checkpoint、配置、Dataset Statistics、输入相机/图像/语言/proprio 和动作反归一化错误。只有官方样例产生有效且对输入有响应的输出，才进入 L1 验收。

**易错原因：** 容易把“环境能启动”与“模型推理链路正确”混为一谈。

---

### A19. Euler 更新只算增量是否完成

**题目：** 已知当前状态 (x=[0.4,-0.2])、速度 (v=[1,-0.5])、步长 (0.2)，求 Euler 更新结果。

**标准答案：** 先算增量 `0.2v=[0.2,-0.1]`，再加到当前状态：

\[
x_{new}=x+0.2v=[0.6,-0.3]
\]

**易错原因：** 容易把“速度乘步长得到的位移”直接当成更新后的状态。

---

### A20. Future 准但动作差怎样诊断

**题目：** Future Image 很准但控制成功率低，应检查什么？

**标准答案：** 检查 Action/Future 是否实质耦合；动作归一化、坐标系、关节/gripper、时间同步与 embodiment 对齐；预测未来是否物理可达；并检查 state/action loss 平衡。可用 Future-Loss Ablation、Action Shuffle 和真实执行验证。

**易错原因：** 容易只回答 loss 平衡，忽略动作接口与未来可执行性。

---

### A21. Model Exploitation

**题目：** Planner 为什么可能让 World Model 的小误差变成现实中的大失败？

**标准答案：** Planner 搜索并选择预测价值最高的动作，可能主动找到 World Model 在分布外区域最乐观的误差，因此集中选择“模型高分、现实失败”的动作。

**易错原因：** 只记得模型会打错分，没有抓住 Planner 的优化过程会主动寻找并放大漏洞。

## B. 已修正但需要间隔复习

### B1. Flow 训练与推理为什么不同

**题目：** 为什么训练能计算 \(A-\epsilon\)，推理不能？

**标准答案：** 训练数据提供真实动作 \(A\)，推理时 \(A\) 正是未知答案。推理只能从随机噪声开始，反复预测速度并积分得到 action chunk。

---

### B2. cVAE 与 Flow 怎样生成动作

**题目：** 两者的生成机制有什么区别？

**标准答案：** cVAE 采样 latent \(z\)，Decoder 通常一次生成连续轨迹；Flow 从动作噪声开始，多次预测速度并积分。

---

### B3. LAPA 三阶段监督

**题目：** 三阶段的输入、输出与监督是什么？

**标准答案：**

```text
阶段1：(o_t,o_(t+1)) → z_t
       用 z_t 重建/预测真实 o_(t+1)

阶段2：(o_t,l) → z_hat_t
       监督为阶段1产生的伪标签 z_t

阶段3：(o_t,l) → a_hat_t
       监督为真实机器人动作 a_t
```

只有阶段 1 可以看 \(o_{t+1}\) 来反推变化；阶段 2、3 部署式输入不能偷看未来。

---

### B4. Loss Scaling

**题目：** 主要防什么？为什么 unscale？scale 太大怎样？

**标准答案：** 主要防 FP16 小梯度 underflow。放大 loss 后得到放大梯度，优化器前必须 unscale **gradient** 恢复真实尺度，再裁剪和更新。scale 太大可能 overflow，产生 inf/NaN 并跳过更新。

---

### B5. AdamW 的解耦

**题目：** Weight Decay 与 Adam 的什么路径解耦？

**标准答案：** Weight Decay 不进入 Adam 的一阶矩、二阶矩和自适应缩放路径；它作为独立参数衰减路径更新权重。两条路径都会改变参数。

---

### B6. `from_pretrained()`

**题目：** 它会启动预训练吗？

**标准答案：** 不会。它加载已有配置和权重并实例化组件，之后可以推理或继续微调。

---

### B7. Transformer 与 Scheduler

**题目：** 视频扩散推理中两者分别做什么？

**标准答案：** Transformer 根据 \(x_t,t,context\) 预测噪声或 velocity；Scheduler 根据模型输出、\(x_t\) 与时间步公式计算 \(x_{t-1}\)。

---

### B8. Causal Mask 与 KV Cache

**题目：** 两者分别解决什么？

**标准答案：** Causal Mask 防止当前位置偷看未来；KV Cache 缓存每层每个 head 的历史 K/V，减少解码时重复计算。错误传播来自错误 token 进入上下文，不是 cache 本身。

---

### B9. Streaming、Self-Forcing 与 Closed Loop

**题目：** 三者是什么维度？

**标准答案：** Streaming/Causal 是推理生成方式；Self-Forcing 是用模型自身生成历史缩小训练—推理差异的训练方法；Closed Loop 是执行后读取真实环境观察并纠偏的控制机制。

---

### B10. Future Head 中三个量的角色

**题目：** \(o_t,a_t,o_{t+1}\) 各是什么？

**标准答案：** \(o_t\) 是当前状态条件；\(a_t\) 是从 \(t\) 到 \(t+1\) 执行的动作条件；\(o_{t+1}\) 是训练监督答案。三者必须严格时间对齐。

---

### B11. Latent Action 是否是真实动作

**题目：** Latent action 能控制视频，是否等于机器人可执行动作？

**标准答案：** 不等于。它是能解释视觉变化的潜在控制因素，没有天然的关节单位、坐标系、力度和硬件语义，仍需 latent-to-real 对齐与安全验证。

---

### B12. DDP 同步什么

**题目：** 每张 GPU 放什么，怎样保持参数一致？

**标准答案：** 每张 GPU 放完整模型和不同数据，反向后 all-reduce 梯度并平均；各卡使用相同初始参数和相同聚合梯度更新，因此参数保持一致。

---

### B13. Tokenizer 小词表的代价

**题目：** 小词表为什么不一定更省总计算？

**标准答案：** Embedding/输出层较小，但单词会被切得更碎，token 序列变长，Transformer Attention 与解码计算增加。

---

### B14. RoPE 为什么表示相对位置

**题目：** 为什么旋转后的 Q/K 点积包含相对距离？

**标准答案：** Q、K 分别按位置旋转，点积会抵消共同旋转，只保留与位置差 \(j-i\) 相关的项，因此相同相对距离具有一致关系。

## C. 每次复习记录

| 日期 | 题号 | 结果 | 下一步 |
|---|---|---|---|
| 2026-11-06 | A1 | 关键词不稳 | 近期再测 |
| 2026-11-06 | A2 | 讲解后修正 | 近期手算一次 |
| 2026-11-06 | A3 | 未能独立补全 Action Head | 近期再测 |
| 2026-11-06 | B2 | 正确 | 间隔复习 |
| 2026-11-06 | Advantage | 正确 | 间隔复习 |
| 2026-11-06 | A1 | Day26 准确闭卷写出 | 再答对一次后移入 B 区 |
| 2026-11-06 | A3 | Day26 准确补全 | 再答对一次后移入 B 区 |
| 2026-11-06 | A9 | 首轮遗漏 Usage，复测通过 | 近期再测 |
| 2026-11-06 | A10 | 讲解后能说出两种验证 | 近期再测 |
| 2026-11-07 | A9 | DreamZero 分类首轮遗忘，复测通过 | 继续近期复习 |
| 2026-11-07 | A11 | 首轮混淆 Coupling/Usage，复测通过 | 近期再测 |
| 2026-11-07 | A12 | 首轮误算 320，复测为 350 | 近期再测 |
| 2026-11-07 | Binning | 完整手算正确 | 间隔复习 |
| 2026-11-07 | A14 | 首轮只答等级名称 | 近期再测 |
| 2026-11-07 | A15 | 讲解后列出有效性检查 | 近期再测 |
| 2026-11-07 | A16 | 首轮不知道，复测通过 | 近期再测 |
| 2026-11-07 | A17 | 复测完整通过 | 再答对一次后移入 B 区 |
| 2026-11-07 | A11 | Vid2World 分类复测通过 | 继续近期复习 |
| 2026-11-07 | A18 | 首轮将失败原因当成烟雾测试条件，讲解后准确通过 | 近期再测一次 |
| 2026-11-07 | A14 | Day29 最终综合自测未作答 | 下次学习后再抽查，不在当天追问 |
| 2026-11-07 | Day29 排错顺序 | 完整准确通过 | 转为间隔复习 |
| 2026-11-11 | A1 | π 系列五关键词准确通过 | 转为间隔复习 |
| 2026-11-11 | A11 | Vid2World 四维分类准确通过 | 转为间隔复习 |
| 2026-11-11 | A19 | 两次只算/误算更新量，讲解后理解 | 下一阶段开始前再手算一次 |
| 2026-11-11 | A20 | 首轮只回答 loss 平衡，补测通过 | 近期再测 |
| 2026-11-11 | A21 | 讲解后能准确解释 | 近期再测 |
| 2026-11-11 | Gradient Clipping | 首轮遗忘，补测通过 | 与 Loss Scaling 间隔对比 |
