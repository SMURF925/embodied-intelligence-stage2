# Stage 2 Baseline 复现决策卡

> 决策日期：2026-11-07  
> 当前目标：优先完成可验证的 L1，再进入小规模 L2；不做大型模型 L3 训练复现。

## 主 Baseline

**Cosmos Policy（LIBERO 官方 checkpoint）**

### 目标层级

```text
本机 L0 代码审计
→ 云端 L1 样例推理
→ 稳定后进入 L2 小规模评测
```

### 评测环境

LIBERO 仿真环境。

### 云端硬件

- Linux + CUDA；
- 一张 NVIDIA GPU；
- 官方基础 LIBERO Policy 推理最低约 6.8 GB VRAM；
- 实际建议 12–16 GB 或以上显存，预留依赖和运行开销。

官方依据：[Cosmos Policy Repository](https://github.com/NVlabs/cosmos-policy)

### L1 最小验收

- [ ] 成功加载官方 LIBERO checkpoint、配置和 dataset statistics；
- [ ] 输入官方样例 observation；
- [ ] 输出 shape 与 dtype 正确的 action chunk；
- [ ] 输出无 NaN/inf；
- [ ] 输出不全零、不恒定、不全部边界饱和；
- [ ] 反归一化后的动作范围合理；
- [ ] 改变 observation 后动作能发生合理变化；
- [ ] 记录配置、版本、显存峰值和推理时间；
- [ ] 保存输入摘要、动作输出与完整日志。

### L2 最小验收

- [ ] 固定一个 LIBERO 任务；
- [ ] 固定 checkpoint 和环境版本；
- [ ] 使用三个固定 seeds；
- [ ] 每个 seed 运行十个 episodes；
- [ ] 总计三十个 episodes；
- [ ] 记录每个 seed 成功率；
- [ ] 记录总体和平均成功率；
- [ ] 固定 Action Chunk、open-loop steps 和其他执行参数；
- [ ] 保存失败 episode 日志；
- [ ] 重复运行结果保持接近。

## 备选 Baseline

**iVideoGPT 64×64 action-conditioned 下游 checkpoint**

可选：BAIR、RoboNet 或 VP2 `act-cond` checkpoint。

禁止使用 OXE `act-free` checkpoint 替代动作条件实验，因为它没有学习动作条件响应。

官方依据：[iVideoGPT Repository](https://github.com/thuml/iVideoGPT)

### 备选 L1 验收

```text
Context Frames + Action
→ Action-Conditioned Future Rollout
→ 保存预测视频、配置、显存和推理时间
```

## 切换条件

满足任一条件，即记录证据并切换备选：

1. Cosmos checkpoint、配置、dataset statistics 或 LIBERO 资源无法取得；或在干净环境按官方版本重装后仍存在无法解决的版本断裂。
2. 官方最低单卡配置仍超过云端显存或费用硬预算，无法在预算内完成有效 L1。

## 当前明确不做

- Cosmos Policy L3 完整训练；
- Cosmos Best-of-N Model-Based Planning；
- DreamZero 多 GPU 自托管推理和完整训练；
- 真实机器人 Stage 2 验收；
- 同时展开多个大型模型的完整对比评测。

## 故障记录模板

```text
日期：
仓库 commit：
操作系统 / CUDA / Driver：
GPU 与显存：
Python / PyTorch：
Checkpoint：
执行命令：
完整错误：
已经尝试：
剩余假设：
是否触发切换条件：
```
