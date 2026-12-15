# Day 29：把 Baseline 变成可执行复现计划

> 完成日期：2026-11-07  
> 状态：正文学习完成并基本掌握；学习者选择结束当天学习，最终综合自测未作答，不据此判为未过关

## 1. 今日目标

把 Day 28 选出的 Cosmos Policy 主 baseline，从“准备复现”改写成可以逐项执行和验收的计划：

```text
冻结版本
→ 验证环境
→ 跑通 L1 官方样例
→ 做 L2 小规模评测
→ 分析失败
→ 达到停止条件时切换备选
```

当前范围：本机负责代码阅读、配置提取和日志整理；云端负责 CUDA 推理与 LIBERO rollout。最低目标为 L1，稳定后进入 L2；不做从头训练、论文规模 L3 或真实机器人部署。

## 2. 复现契约与版本冻结

主 baseline：Cosmos Policy 的 LIBERO 官方 checkpoint。

```text
本机：L0 代码与配置审计
云端：L1 样例推理
进阶：L2 固定协议的小规模 LIBERO 评测
```

执行当天必须记录仓库 commit，并只使用该 commit 对应的 README、`SETUP.md`、`LIBERO.md`、配置和 checkpoint 接口。不能把不同日期的 README 命令、博客教程和当前代码混在一起。

原因：仓库会改变依赖、配置字段、checkpoint 路径和评测默认值。只有冻结 commit，失败日志才可以定位，成功结果才可以复现。

## 3. 环境烟雾测试不等于 L1

环境烟雾测试至少确认：

- Python 能启动；
- PyTorch 能导入；
- `cosmos_policy` 能导入；
- `torch.cuda.is_available()` 为 `True`；
- GPU 型号能够读取。

它只能说明 Python、核心依赖和 CUDA 基础链路可用，不能证明：

- checkpoint 正确；
- 模型配置匹配；
- Dataset Statistics 匹配；
- 图像、语言和 proprio 输入正确；
- 动作反归一化正确。

这些必须在 L1 推理中继续检查。

## 4. L1 分成两层

### L1-A：动作链路

```text
官方样例 Observation + 任务描述
→ 加载 checkpoint、配置和 Dataset Statistics
→ Action Chunk
```

至少检查：shape、dtype、NaN/inf、min/max、是否全零、是否恒定、是否全部饱和到边界、反归一化后范围，以及更换 Observation 后动作是否变化。

### L1-B：完整 Quick Start

除了 Action Chunk，还应保存：

- future primary image；
- future wrist image；
- value prediction。

动作输出有效但 future/value 为空，只能说明 L1-A 动作路径跑通，不能说明完整 Quick Start 已通过。

## 5. Dataset Statistics 为什么关键

模型训练时看到的是按特定统计量归一化的数据。如果推理使用错误统计量：

```text
模型以为输入处于训练尺度
→ 实际 proprio/action 尺度不匹配
→ 模型输出落在错误的归一化区间
→ 反归一化后动作幅度或方向异常
```

因此 checkpoint、配置和 Dataset Statistics 是一套相互匹配的接口，不能随意混用。

## 6. L2 小规模评测

建议按两步推进：

```text
L2-A：1 个任务 × 1 个 seed × 10 episodes
L2-B：1 个任务 × 3 个 seeds × 每个 10 episodes
```

已确定 seeds：

```text
L1：42
L2：[42, 43, 44]
```

任务成功以 LIBERO 环境返回的 success 为准，不靠“视频看起来不错”主观判断。成功率必须和 checkpoint、环境版本、任务、seed、episode 数、Action Chunk、open-loop steps 等配置一起记录。

## 7. 日志与计时

至少保存：

- 日期与仓库 commit；
- GPU、Driver、CUDA、PyTorch 和 Python；
- checkpoint、配置和 Dataset Statistics；
- seed 与完整命令；
- 输入任务和 Observation 摘要；
- Action Chunk 的 shape、dtype、min/max、NaN/inf；
- future images 与 value；
- 峰值显存与推理时间；
- 完整终端日志和失败现象。

CUDA 默认异步执行。测量 GPU 推理时间时，要在计时边界同步 GPU，否则可能只测到任务提交时间，而没有等待实际计算完成。

## 8. 失败分类

```text
感知错误：识别错对象、位置或相机画面
动作错误：方向、幅度、gripper 或 chunk 不合适
闭环错误：产生偏差后没有根据真实新观察及时纠正
```

示例：拿错颜色杯子属于感知错误；过早闭合 gripper 属于动作错误；已经偏离却继续执行旧动作属于闭环错误。

## 9. 排错顺序

```text
1. 版本与路径：commit、checkpoint、配置和统计文件
2. 环境：Driver、CUDA、PyTorch、Python 和容器
3. 输入：图像方向、相机顺序、shape、dtype、语言和 proprio
4. 归一化与反归一化
5. 模型配置：chunk、去噪步数、camera/proprio flags
6. 最后才调整性能和推理参数
```

如果 Action Chunk 全零，优先检查：

```text
Checkpoint 是否真正加载
→ Config 是否对应
→ Dataset Statistics 是否正确
→ Observation 是否全零或 shape 错误
→ 反归一化/裁剪是否错误
→ 最后再考虑推理参数
```

每轮只改一个变量。若同时修改图像预处理、归一化、chunk size 和去噪步数，即使结果变好，也无法判断真正原因。

## 10. 停止条件

- 云 GPU 不满足官方 CUDA 或显存条件；
- checkpoint、配置、统计文件或数据持续无法取得；
- 固定 commit、干净环境重建两次仍出现同一阻塞；
- 超过预先设定的有效排错时间或云端费用上限。

当前预算字段：

```text
有效排错时间上限：TBD，执行前填写
云端费用上限：TBD，租用前填写
```

达到停止条件后，保存证据并切换到 iVideoGPT action-conditioned 备选，不无限排错。

## 11. 今日学习表现

掌握较好：

- 能准确划分本机与云端职责；
- 能解释为什么必须冻结 commit 并保存实际环境；
- 能区分环境烟雾测试和 L1 推理验收；
- 能解释 Dataset Statistics 错配如何造成动作尺度错误；
- 能识别 CUDA 异步计时问题；
- 能区分感知、动作和闭环错误；
- 能完整写出全零动作的排错顺序，并理解单变量原则。

## 12. 需要复习的薄弱点

- 最终综合自测未完成，因此 L0–L3 的“验收证据”仍需下次口述确认。
- 需要补做“输出数值正常但不同 Observation 得到几乎相同动作”的输入敏感性判断。
- 需要补做 L1-B 中 future image 与 value 各自提供什么诊断证据。
- Vid2World 四维分类与 Cosmos/DreamZero Generation 仍作为历史间隔复习题保留。
- 云端执行前必须填写排错时间和费用硬上限，目前不能把 `TBD` 当成正式 Stop Rule。

## 13. 五句总结

1. 可复现计划必须冻结 commit、官方文档、checkpoint、配置和 Dataset Statistics。
2. 环境烟雾测试只证明 Python、依赖和 CUDA 基础链路可用，不等于 L1 通过。
3. L1 要验证动作有效性与输入响应，完整 Quick Start 还要保存未来图像和 value。
4. L2 的成功率必须绑定任务、版本、seed、episode 和闭环执行参数，不能只报告一个百分比。
5. 排错应按版本、环境、输入、归一化、配置和性能的顺序逐项进行，并坚持一次只改一个变量。
