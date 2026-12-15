# Day 28：Baseline 复现决策

> 今日目标：不再停留在“哪个模型更强”，而是根据本机、云端预算、代码完整度和验收目标，确定一个主 baseline 与一个备选 baseline。

## 1. 先定义什么叫复现

复现分四级：

```text
L0 代码理解：能定位数据、模型、checkpoint 和评测入口。
L1 样例推理：能加载官方 checkpoint，得到一个有效输出。
L2 小规模评测：固定任务、seed 和 episode 数，得到可重复指标。
L3 训练复现：按论文设置训练并接近报告结果。
```

当前目标应设为 `L1 -> L2`。在没有 NVIDIA CUDA 的本机上直接把目标设成大型 WAM 训练复现，会把时间耗在硬件不可能条件上。

## 2. 候选与硬约束

| 候选 | 主要角色 | 官方 checkpoint/代码 | 推理硬件直觉 | 训练成本 | WAM 相关度 |
|---|---|---|---|---|---|
| Cosmos Policy | Policy + WM + Value | 完整 | 云端单张 NVIDIA GPU 可做基础推理 | 极高 | 很高 |
| DreamZero | Joint WAM Policy | 完整但重 | 官方至少 2 张高端 CUDA GPU | 极高 | 很高 |
| iVideoGPT | AR World Model | 完整，有小模型 | 相对轻，适合先跑推理 | 中高 | 中高 |
| Vid2World | Causal Diffusion Simulator | 有训练/推理/checkpoint | CUDA 环境，训练示例多卡 | 高 | 高 |
| WorldVLA | Joint AR WAM | 代码入口已演进 | 需先审计版本和 checkpoint | 高 | 很高 |
| OpenVLA | VLA Policy | 成熟 | 云端单卡较现实 | 中等 | 中，可做扩展基线 |

## 3. 当前主备选择

### 主 baseline：Cosmos Policy 的 LIBERO 官方 checkpoint 推理

目标层级：先做 `L1`，再尝试 `L2`。

选择理由：

1. 与 Stage 2 的 WAM 主线最直接：动作、未来状态和 value 在统一模型中生成。
2. 官方仓库提供 checkpoint、样例 observation、LIBERO 配置和评测入口。
3. 基础 LIBERO 推理的官方显存要求约 6.8 GB，比 DreamZero 的多 GPU 门槛现实。
4. 可以先只验证直接 Policy，再决定是否加入 future/value 和 planning。

最大限制：本机没有 NVIDIA CUDA，需要租用或借用云端 NVIDIA GPU；训练复现不列入当前最低目标。

### 备选 baseline：iVideoGPT 小模型推理

目标层级：`L1`，必要时做一个 action-conditioned rollout。

选择理由：

1. 官方提供较小的 tokenizer/transformer checkpoint。
2. AR token 数据流清晰，便于验证 Day 6、Day 9-15 与 Day 27 的知识链。
3. 即使不能完成机器人 Policy，也能先跑通 interactive world model 的核心输入输出。

最大限制：它主要是 Simulator/World Model，不能代替 WAM Policy 的完整闭环。

## 4. 为什么暂不选其他路线

```text
DreamZero：研究价值高，但官方推理至少双 GPU，14B 模型不适合作为第一次复现。
Vid2World：适合研究 causal simulator，但当前目标更偏可执行 WAM Policy。
WorldVLA：概念相关，但需要先确认当前仓库版本、原始 checkpoint 和评测入口是否一一对应。
OpenVLA：工程成熟，但本身不是显式 WAM；更适合作为后续“VLA + Future Feature Head”对照组。
```

## 5. 加权决策

给指标设权重：

| 指标 | 权重 |
|---|---:|
| L1 推理可达性 | 0.25 |
| 官方代码/checkpoint 完整度 | 0.20 |
| WAM 主线相关度 | 0.20 |
| L2 评测入口清晰度 | 0.20 |
| 学习收益 | 0.15 |

总分：

\[
S=0.25r_1+0.20r_2+0.20r_3+0.20r_4+0.15r_5
\]

请为每项打 `1-5` 分。计算示例：若某候选得分为 `4,5,5,4,5`：

\[
S=0.25\times4+0.20\times5+0.20\times5+0.20\times4+0.15\times5
\]

\[
S=1.00+1.00+1.00+0.80+0.75=4.55
\]

## 6. 环境选择

### 评测环境：LIBERO

选择原因：Cosmos Policy 官方提供对应 checkpoint、数据统计和评测文档；任务成功率也比纯视频质量更接近 Policy 验收。

### 暂不作为主环境

- RoboCasa：场景丰富，但环境和资源更重。
- SimplerEnv：更适合部分 VLA 的 sim-to-real 评测，不是 Cosmos Policy 当前最短入口。
- 真实机器人：动作单位、安全和硬件接口尚未准备，不作为 Stage 2 验收。

## 7. 2 小时安排

### 0-30 分钟：确认复现层级

写清楚自己做 L0、L1、L2 还是 L3，不允许只写“复现论文”。

### 30-70 分钟：仓库审计

为每个候选检查：许可证、最近更新、checkpoint、安装文档、数据、评测脚本、硬件要求。

### 70-100 分钟：加权评分

至少比较 Cosmos Policy、DreamZero、iVideoGPT、Vid2World。

### 100-120 分钟：锁定主备方案

写出主方案失败时切换备选的明确条件。

## 8. 今日输出物

```text
主 baseline：
目标层级：L__
评测环境：
需要的云端硬件：
最小输出：

备选 baseline：
切换条件：

我明确不做的部分：
```

## 9. 过关标准

- 主 baseline、备选和评测环境都已确定。
- 每个选择都有官方代码、checkpoint、硬件和验收证据。
- 明确区分本地阅读、云端推理和大规模训练。
- 能说出何时停止排错并切换备选方案。
