# Stage 2.5 Day 15 实验记录：Cosmos Policy / LIBERO 基线

> 以下是 2026-12-02 的历史 L0 审计；2026-12-14 的云端 L1 和小规模 L2 结果见文末，不要把旧状态当作当前状态。

## 学习与可复现性

- 新接触的 API：`dataclass` 用于报告字段；`Path` 用于保存 JSON；`validate()` 拒绝把缺少输出证据的报告标为 L1/L2。
- 提示等级：H0（报告工具已有实现，本次主要做文档与硬件审计）。
- 一次代码修改：将报告里的占位 commit 换成已核对的真实 commit，并记录 L0 的运行边界。
- 预期：L0 报告验证通过，前向输出、时延、显存、成功率仍为空。
- 实际：在 Windows 本机运行 `python -m stage2_5.labs.day15_baseline_report`，输出 `validation errors: []`；生成 `stage2_5/artifacts/day15/baseline_report.json`。WSL 下的 Day15 pytest 尚待复核。

## 来源与设备

| 项目 | 审计结果 |
|---|---|
| 官方仓库 | https://github.com/NVlabs/cosmos-policy |
| 审阅 commit | `18a2accadf4e7a3531e56754102af5a24d2316da`；审阅了该版本的 README、SETUP、LIBERO 文档 |
| 检查点 | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B`；未下载 |
| 目标任务 | LIBERO-10；官方也支持 `libero_spatial`、`libero_object`、`libero_goal` |
| 本机 | Windows 10 + WSL2 Ubuntu 24.04；RTX 3060 Laptop GPU，6144 MiB 显存 |
| 本机 PyTorch | WSL 虚拟环境中 `2.12.1+cu126`，`torch.cuda.is_available() == True`，CUDA 张量计算已由用户验证 |
| 官方环境 | Linux x86-64、Docker + NVIDIA Container Toolkit；官方 LIBERO 命令使用 `uv`、Python 3.10、`cu128` |
| 显存判断 | 官方 README 给 LIBERO 基线推理标注 **6.8 GB**；本机 6 GiB 低于该要求。已装 PyTorch CUDA 并不代表该模型可运行 |

审阅链接：[固定版本 README](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/README.md)、[固定版本 SETUP](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/SETUP.md)、[固定版本 LIBERO](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/LIBERO.md)、[官方模型卡](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B)。

## 接口审计（均为官方声明，非本机推理结果）

| 项目 | 官方约定 |
|---|---|
| 图像输入 | 第三人称 agentview 与腕部 eye-in-hand 两路 RGB 图像，单路 224×224；常见原始观察由预处理转换 |
| 文本输入 | 自然语言任务描述；示例使用预计算 T5 文本嵌入缓存 |
| 本体状态 | 9 维：夹爪关节 2、末端位置 3、四元数 4；按数据统计量归一化 |
| 动作输出 | 长度 16 的动作块，每步 7 维（末端 6 自由度控制 + 夹爪）；推理后按统计量反归一化 |
| 额外输出 | 未来本体状态、两路未来图像与未来状态价值；实际形状/数值未观测 |
| 环境接口 | LIBERO 仿真任务集；官方示例默认每任务 50 次，10 任务共 500 次；本地未启动 |
| 动作执行 | 示例 `chunk_size=16`、`num_open_loop_steps=16`；真实控制频率未在本审计中确定 |
| 成功标准 | 环境逐 episode 反馈成功/失败，统计 successes / episodes；本地无评估结果 |

## 证据等级与后续条件

- **L0 已完成**：报告生成成功、`validate() == []`；报告中的输出 shape、finite、时延、峰值显存、episode 均为 null/空。
- **L1 未执行**：需要在满足官方环境与显存要求的设备上加载真实检查点，用官方样例输入运行前向，并记录输出、时延及峰值显存。
- **L2 未执行**：L1 之后固定任务/种子，运行 LIBERO 多次闭环，保存成功和失败轨迹，统计成功率。
- 失败案例：本机无模型执行或环境轨迹，因此暂无可归因案例；当前障碍是官方标注的 LIBERO 显存门槛高于本机显存，且本机尚未配置官方 Docker 环境。

阶段判断：完成了基线接口与资源审计，不能将报告工具的成功当作 Cosmos Policy 推理成功。

## 2026-12-14 云端补做：L1 与小规模 L2

- 官方仓库固定在 `18a2accadf4e7a3531e56754102af5a24d2316da`；使用 A10、Python 3.10.18、PyTorch `2.7.0+cu128` 和本地 LIBERO 检查点。权重与数据统计文件均已在云端核对，细节见 [云端续做记录](../../stage2/review/Stage2_Cosmos_云端续做记录.md)。
- L1：加载真实检查点，`get_action` 返回有限的 `(16, 7)` 动作，预测 value 为 `0.06342580914497375`，当次峰值 CUDA 分配约 `7.59 GiB`。这证明动作链路可运行，不等于任务成功。
- L2：使用官方评测入口，经 [单任务包装脚本](../../stage2/cosmos_libero_one_task.py) 分别选择 `libero_10` 的原始任务 0、1；两次都固定 seed `195`、确定性模式、`chunk_size=16`、`num_open_loop_steps=16`、5 步动作去噪，并取各任务默认初始状态 0–9。任务 0 文本为 `put both the alphabet soup and the tomato sauce in the basket`；任务 1 文本为 `put both the cream cheese box and the butter in the basket`。

| 原始任务 | 默认初始状态 | 成功/回合 | 墙钟耗时 | 云端终端日志 |
|---:|---|---:|---:|---|
| 0 | 0–9 | 10/10 | 924 秒 | `/mnt/workspace/cosmos-policy-one-task/task0-n10.log` |
| 1 | 0–9 | 10/10 | 840 秒 | `/mnt/workspace/cosmos-policy-one-task/task1-n10.log` |

任务 1 的持久化日志已由用户逐条核对：`SOURCE_TASK_ID 1`、10 条 `Success: True`、`Total episodes: 10`、`Total successes: 10`、`EXIT_CODE=0`；任务 0 的日志也已逐条核对。总计 20/20，但两个任务都属于把物品放入篮子的操作，**不能当作整个 LIBERO-10 的成功率，更不是论文三 seed、四任务组的复现**。当前小规模 L2 验收完成；跨任务类型的评测和完整基准评测属于后续扩展。两份原始日志的 Mac 归档见下一段。

两份原始日志随后已打包归档到 [项目内压缩包](../../stage2/artifacts/cosmos_policy/cosmos-policy-l2-logs.tar.gz)，SHA-256：`0ba77609f26dacdd50c55bb4ba9028577b40e8b8bb8533c3da0cbffb3139798d`。从压缩包直接核验两份日志各有 10 条成功和最终 10/10 汇总；任务 1 回放仍未逐帧检查。
