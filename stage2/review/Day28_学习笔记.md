# Day 28：Baseline 复现决策

> 完成日期：2026-11-07  
> 主题：根据硬件、代码、checkpoint、评测入口和验收目标，确定主 baseline 与备选 baseline

## 1. 四级复现定义

| 等级 | 目标 | 验收证据 |
|---|---|---|
| L0 | 代码理解 | 定位数据、模型、checkpoint、推理和评测入口，画出数据流 |
| L1 | 样例推理 | 加载官方 checkpoint，对官方样例产生有效输出 |
| L2 | 小规模评测 | 固定任务、seed、episode 和版本，得到可重复指标 |
| L3 | 训练复现 | 按论文设置训练，并得到接近报告的结果 |

当前路线：

```text
本机：L0
→ 云端 NVIDIA GPU：L1
→ L1 稳定后：LIBERO 小规模 L2
```

暂不做 L3，因为缺少论文规模的 CUDA 算力、数据、时间和工程预算。

## 2. L1 与 L2 的本质区别

```text
L1：checkpoint 能否正确运行一次并产生有效输出？

L2：模型在固定评测协议下表现怎样，结果能否重复？
```

Cosmos L1：一个官方 observation 输入，得到有效 action chunk，并记录环境、显存和时间。

Cosmos L2：固定 LIBERO 任务、checkpoint、seed、episode 数和动作执行设置，得到可重复成功率。

## 3. 硬约束与评分指标

硬约束不满足就不能执行：

- 没有所需 CUDA；
- checkpoint 或数据不可获取；
- 显存/费用超过预算；
- 代码与 checkpoint 版本断裂；
- 许可证不允许目标用途。

评分指标用于在可执行候选中排序：

- WAM 相关度；
- 学习收益；
- 文档和代码完整度；
- 评测入口清晰度；
- 推理便利性。

正确顺序：

```text
先检查硬约束
→ 淘汰不可执行方案
→ 再做加权评分
```

## 4. 官方仓库审计

审计日期：2026-11-07。仓库状态会变化，真正执行前需再次核对 README。

### Cosmos Policy

官方 README 给出 LIBERO 基础 Policy 推理单卡约 6.8 GB VRAM；RoboCasa 约 8.9 GB；ALOHA 约 6.0 GB。还提供 LIBERO checkpoint、数据统计、配置、样例 observation 和评测文档。

训练成本远高于推理：论文中的 LIBERO 训练使用 64 张 80 GB H100 约 48 小时，因此当前只做 L1→L2，不做 L3。

官方仓库：[NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy)

### DreamZero

当前官方仓库已提供预训练 checkpoint、分布式推理服务器、仿真评测、视频保存、LoRA/完整微调和新 embodiment 指南。自托管仍面向 GB200/H100 等高端环境，另有需要申请的托管 API 评测入口。

官方仓库：[dreamzero0/dreamzero](https://github.com/dreamzero0/dreamzero)

### iVideoGPT

官方提供推理、训练、MBRL 代码以及多个 checkpoint。64×64 小模型适合作为 L1 备选。

关键边界：OXE 通用 checkpoint 当前是 action-free 或 goal-conditioned；要验收 action-conditioned rollout，应选 BAIR、RoboNet 或 VP2 的 `act-cond` checkpoint。

官方仓库：[thuml/iVideoGPT](https://github.com/thuml/iVideoGPT)

### Vid2World

官方已发布训练、推理、评测和 checkpoints，但还需要基础视频模型和 I3D 等资源。它更适合 causal simulator 研究，不是当前可执行 Policy 主目标。

官方仓库：[thuml/Vid2World](https://github.com/thuml/Vid2World)

### WorldVLA / RynnVLA-002

原 WorldVLA 入口已升级到 RynnVLA-002。当前官方仓库提供模型、训练与 LIBERO 评测代码、连续 Action Transformer，以及 World Model / Action World Model checkpoints。

因此不能继续把它简单判断为“代码不完整”；但 README 没有像 Cosmos 一样明确列出最低显存，需进一步核对后再决定是否提升为候选。

官方仓库：[Alibaba-DAMO-Academy/RynnVLA-002](https://github.com/alibaba-damo-academy/RynnVLA-002)

## 5. 加权评分

权重：

| 指标 | 权重 |
|---|---:|
| L1 推理可达性 | 0.25 |
| 代码/checkpoint 完整度 | 0.20 |
| WAM 主线相关度 | 0.20 |
| L2 评测入口清晰度 | 0.20 |
| 学习收益 | 0.15 |

\[
S=0.25r_1+0.20r_2+0.20r_3+0.20r_4+0.15r_5
\]

| 候选 | 评分 | 总分 |
|---|---|---:|
| Cosmos Policy | 4,5,5,5,5 | 4.75 |
| DreamZero | 2,5,5,4,5 | 4.05 |
| iVideoGPT | 5,5,3,3,4 | 4.05 |
| Vid2World | 3,4,4,3,4 | 3.55 |

学习者四项总分计算全部正确。

DreamZero 与 iVideoGPT 同分，但备选仍选 iVideoGPT，因为它的模型规模和自托管硬件门槛更符合“主方案失败后快速完成 L1”的职责。

## 6. 最终决策

### 主 Baseline

```text
Cosmos Policy（LIBERO 官方 checkpoint）
```

目标层级：先 L1，稳定后进入 L2。

评测环境：LIBERO。

云端硬件：Linux + CUDA，单张 NVIDIA GPU；官方基础推理最低约 6.8 GB VRAM，实际建议 12–16 GB 或以上以预留环境开销。

### L1 最小输出

- 加载官方 LIBERO checkpoint 和配置；
- 输入官方样例 observation；
- 输出 shape、dtype 和范围合理的 action chunk；
- 无 NaN/inf，不全零、不恒定、不全部饱和；
- 保存配置、日志、显存、推理时间和动作结果。

### L2 最小指标

- 固定一个 LIBERO 任务；
- 三个固定 seeds；
- 每个 seed 运行十个 episodes；
- 总计三十个 episodes；
- 记录每个 seed、总体和平均成功率；
- 保存失败日志，检查重复运行结果是否接近。

## 7. 有效输出检查

正确 shape 不等于有效输出。Action Chunk 全零不能通过 L1。

需要检查：

- NaN/inf；
- 全零、恒定或边界饱和；
- 反归一化后的合理范围；
- 更换 observation 后动作是否变化；
- checkpoint、配置和 dataset statistics 是否匹配；
- 固定 seed 时是否能复现。

## 8. L2 成功率手算

```text
Seed 1：8/10 = 80%
Seed 2：7/10 = 70%
Seed 3：9/10 = 90%
```

总体：

\[
(8+7+9)/30=80\%
\]

三个 seed 成功率平均：

\[
(80\%+70\%+90\%)/3=80\%
\]

学习者计算正确。

不能只记录“80%”，还要记录 checkpoint、环境版本、任务、seed、episode、Action Chunk 和 open-loop steps，否则结果不可复现，也无法解释差异。

## 9. 备选 Baseline

```text
iVideoGPT 64×64 action-conditioned 下游 checkpoint
```

可选 BAIR、RoboNet 或 VP2 `act-cond` checkpoint。不能使用 `ivideogpt-oxe-64-act-free` 验收 action-conditioned rollout，因为其训练没有动作条件，接口即使接受动作张量，也不能证明输出会正确响应动作。

## 10. 切换条件

1. Cosmos checkpoint、配置、数据统计或 LIBERO 资源无法取得；或在干净环境按官方版本重装后仍有无法解决的版本断裂。
2. 官方最低单卡配置仍超过云端显存或费用硬预算，无法在预算内完成有效 L1。

排错应保存环境、版本、完整报错和已尝试步骤，再切换备选。

## 11. 当前明确不做

- Cosmos Policy L3 完整训练；
- Best-of-N Model-Based Planning；
- DreamZero 多 GPU 自托管推理或完整训练；
- 真实机器人 Stage 2 验收；
- 同时展开多个大型模型的完整对比评测。

## 12. 历史复习

Vid2World：

```text
Coupling：Action-conditioned
Generation：Causal Rollout + Diffusion
Representation：Continuous Video Latents
Usage：Interactive Simulator / World Model
```

Cosmos：组内 Latent Diffusion，模态组间可 Parallel 或 AR。

DreamZero：Chunk 间 AR，Chunk 内 Joint Flow。

这些分类首轮仍有遗忘，经定向复测后答对，继续近期复习。

## 13. 五句总结

1. 复现必须明确 L0、L1、L2 或 L3，并用可观察结果验收。
2. 当前主线是本机做 Cosmos L0、云端做 L1，稳定后在 LIBERO 做小规模 L2。
3. 硬约束优先于加权评分；不可执行的高分方案仍应被淘汰。
4. L1 不只检查 shape，还要检查数值、范围、退化输出、配置匹配和输入响应。
5. 主方案失败时按客观条件切换到 iVideoGPT action-conditioned 小模型，而不是无限排错。

## 14. 当前薄弱点

### 近期复习

- L0–L3 需要说出验收证据，不只是等级名称。
- 有效 L1 输出不能全零、恒定或饱和；需检查输入响应和归一化。
- Action-free checkpoint 不能用于验收 action-conditioned rollout。
- Vid2World 四维分类与 Cosmos/DreamZero Generation 仍需回访。

### 已掌握，转为间隔复习

- 加权评分手算。
- 硬约束优先于评分的决策顺序。
- L2 成功率和 Binning 数值计算。

## 15. 今日结论

完成情况：**基本过关**  
掌握最好：主备方案、L1/L2 验收、硬约束与切换条件。  
需要复习：复现等级的证据、有效输出检查、三个模型分类。  
一句核心因果链：**先过硬约束 → 再加权选择 → 定义最小验收 → 固定评测协议 → 达到 Stop Rule 后切换备选。**
