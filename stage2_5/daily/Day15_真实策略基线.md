# Day 15：真实策略基线——Cosmos Policy + LIBERO

> 预计用时：Mac 约 2 小时；Windows/NVIDIA 推理另预留半天
>
> 今天不从头训练大模型。目标是把真实开源策略当作一个可审计系统：知道输入、输出、环境、检查点和成功标准。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 15`，复习 dataclass、Path 和 JSON。真实模型调用以官方示例为准，不要求背 API。

## 0. 两条设备路线

### 路线 A：Mac 现在就能完成（L0）

1. 阅读官方仓库 README、安装说明和 LIBERO 说明。
2. 记录仓库、commit、检查点、任务、输入输出约定。
3. 运行本地报告工具和测试。
4. 不下载大权重，不声称完成真实推理。

### 路线 B：R9000K + NVIDIA（L1/L2）

1. 在 Windows 上优先使用 WSL2 Ubuntu。
2. 按执行当天的官方说明建立独立环境。
3. 先跑单次策略前向，再跑 LIBERO 闭环评估。
4. 记录显存、时延、输出范围、成功率和失败视频。

## 1. 今天使用的真实基线

主路线：

- [Cosmos Policy 官方仓库](https://github.com/NVlabs/cosmos-policy)
- [官方安装说明](https://github.com/NVlabs/cosmos-policy/blob/main/SETUP.md)
- [官方 LIBERO 说明](https://github.com/NVlabs/cosmos-policy/blob/main/LIBERO.md)
- [LIBERO 官方仓库](https://github.com/Lifelong-Robot-Learning/LIBERO)

备用路线（如果主路线与设备不兼容）：

- [iVideoGPT 官方仓库](https://github.com/thuml/iVideoGPT)

注意：依赖版本、检查点名称和显存需求可能更新，执行 Windows 路线时必须重新核对官方说明。不要把本文件中的示例当作永远不变的安装命令。

## 2. 先理解系统边界

至少回答以下问题：

```text
输入图像：几路相机？每路张量形状是什么？
语言输入：任务指令怎样进入模型？
状态输入：是否包含本体状态？维度是什么？
动作输出：单步还是 action chunk？维度、范围和频率是什么？
评估环境：LIBERO 的哪个任务套件？
成功标准：单次成功、平均成功率，还是其他指标？
```

## 3. 证据等级

### L0：静态审计

你读懂并记录了仓库、版本、配置、输入输出接口，但没有运行模型。

### L1：单次前向

真实检查点成功加载；真实样本或官方示例输入得到有限数值输出；记录时延和显存。

### L2：闭环评估

策略在模拟环境里多步执行；固定任务和随机种子；报告成功率，并保存至少一个成功或失败轨迹。

严禁把 L0 写成“模型运行成功”，也不要把只加载权重写成 L1。

## 4. 本地报告工具

`stage2_5/labs/day15_baseline_report.py` 不运行大模型，只负责统一记录证据。先完成：

```bash
python -m pytest stage2_5/tests/test_day15_baseline_report.py -q
python -m stage2_5.labs.day15_baseline_report
```

报告会写入：

```text
stage2_5/artifacts/day15/baseline_report.json
```

等 Windows 推理完成后，用真实结果替换示例字段，并让 `evidence_level` 与证据一致。

## 5. Windows 执行清单

- [ ] `nvidia-smi` 能看到显卡与驱动。
- [ ] WSL2 内能使用 CUDA 版 PyTorch。
- [ ] 记录仓库 commit，不只写“最新版”。
- [ ] 记录准确检查点名称。
- [ ] 先运行官方最小示例，再改自己的输入。
- [ ] 检查动作输出没有 NaN/Inf，范围符合环境约定。
- [ ] 固定任务、种子、episode 数量。
- [ ] 记录成功数/总数，不只展示最好的一次。
- [ ] 保存失败案例并写出可能原因。

## 6. 验收标准

Mac 阶段：

- [ ] 能讲清基线的输入、输出和评估环境。
- [ ] 报告工具测试全部通过。
- [ ] L0 报告字段完整且没有伪造运行结果。

Windows 阶段：

- [ ] 至少达到 L1；条件允许再完成 L2。
- [ ] 命令、版本、时延、显存和输出统计可复查。
- [ ] 能区分模型加载、模型前向和环境成功三件事。

## 7. 阶段结束后的产出

完成 Day 15 后，你应该拥有：

1. 从 Attention 到 TinyGPT 的手写基础。
2. 视频张量、扩散、latent action 与联合世界动作模型的小实验。
3. 动作表征和闭环规划的判断框架。
4. 一份真实策略基线的可复现审计/运行报告。

这比“看完一串资料”更重要：每一层都留下了代码、测试和证据。
