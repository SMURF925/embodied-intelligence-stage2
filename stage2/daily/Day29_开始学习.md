# Day 29：把 Baseline 变成可执行复现计划

> 今日目标：为 Cosmos Policy 的 LIBERO checkpoint 写出能逐项验收的复现计划。今天不追求训练大模型，只追求把模糊目标变成明确输入、输出、命令、日志和停止条件。

## 1. 复现契约

```text
主 baseline：Cosmos Policy
目标：官方 LIBERO checkpoint 的样例推理，随后做小规模固定评测
最低层级：L1
进阶层级：L2
本机职责：读代码、准备配置、保存笔记和结果
云端职责：CUDA 推理与 LIBERO 评测
不做：从头训练、完整论文训练配置、真实机器人部署
```

## 2. 执行前环境表

实际执行时填写，不允许凭印象：

| 项目 | 计划值 | 实际值 |
|---|---|---|
| 操作系统 | Ubuntu，按官方 `SETUP.md` |  |
| GPU | NVIDIA，至少满足官方 LIBERO 推理显存 |  |
| Driver/CUDA | 按仓库锁定版本 |  |
| Python | 官方环境当前使用 3.10 路径 |  |
| 容器/环境 | 官方 Docker + `uv` |  |
| 仓库 commit | 执行当天记录 hash |  |
| checkpoint | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` |  |
| 随机种子 | 固定并记录 |  |

## 3. 五阶段计划

### 阶段 A：代码与版本冻结

```bash
git clone https://github.com/NVlabs/cosmos-policy.git
cd cosmos-policy
git rev-parse HEAD
```

把 commit hash 写入日志。后续所有安装和命令以该 commit 的 `SETUP.md`、`LIBERO.md` 和 README 为准，不混用博客或其他版本命令。

验收：能指出模型加载函数、LIBERO 配置类、样例 observation 和 checkpoint 名称。

### 阶段 B：环境烟雾测试

按官方 `SETUP.md` 构建容器并进入环境。仓库当前 README 给出的 Python 入口形式是：

```bash
uv run --extra cu128 --group libero --python 3.10 python
```

进入后逐项检查：

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

验收：`torch.cuda.is_available()` 为 `True`，并能 import `cosmos_policy`。

### 阶段 C：L1 样例推理

严格使用官方 README 的 Quick Start，不自己重写 pipeline。样例应完成：

```text
sample observation + task description
-> load checkpoint and dataset statistics
-> generate action chunk
-> generate future primary/wrist images
-> generate value prediction
```

必须保存：

- 完整终端日志；
- action chunk 的 shape、min、max 和是否含 NaN；
- future images；
- value；
- 峰值显存与总耗时。

L1 最小成功标准：模型加载成功，动作数值有限，未来图像非空，value 可解析，同一配置可重复运行一次。

### 阶段 D：L2 小规模 LIBERO 评测

从官方 `LIBERO.md` 复制当前版本的评测命令，并在这里记录：

```text
任务套件：先选一个 suite
任务数量：先 1 个
episodes：先 10 个
seed：固定
成功判定：环境返回的 success
```

成功率：

\[
\text{Success Rate}=\frac{N_{success}}{N_{episodes}}
\]

例如 10 次中成功 7 次：

\[
\text{Success Rate}=\frac7{10}=0.7=70\%
\]

不要把 10 episodes 的小样本结果直接宣称为论文复现。它只证明评测链路能工作。

### 阶段 E：分析而不是追分

至少记录三类失败：

```text
感知错误：对象/位置理解错误
动作错误：方向、幅度、gripper 或 chunk 不合适
闭环错误：前段偏差后没有及时纠正
```

若有 future/value 输出，再检查它们是否与动作结果一致。不要只看生成画面是否“好看”。

## 4. 日志模板

```text
日期：
commit：
GPU / CUDA：
checkpoint：
配置：
seed：
命令：
输入任务：
输出 shape：
峰值显存：
推理耗时：
成功率：
失败现象：
下一步只改一个变量：
```

## 5. 排错顺序

```text
1. 版本和路径：commit、checkpoint、数据统计文件是否匹配。
2. 环境：CUDA、PyTorch、依赖和容器是否符合官方文档。
3. 输入：图像方向、相机顺序、本体状态 shape、语言是否正确。
4. 归一化：action/proprio 的统计量是否与 checkpoint 对应。
5. 模型配置：chunk size、denoising steps、camera/proprio flags。
6. 最后才改性能参数，不要一开始同时改多个变量。
```

## 6. 停止与切换条件

以下任一条件满足，就记录证据并切换到 iVideoGPT 备选，而不是无限排错：

- 云 GPU 无法满足官方 CUDA/显存条件；
- checkpoint 或数据访问持续不可用；
- 按固定 commit 的官方文档重建两次仍有同一阻塞错误；
- 预计费用超过自己预先设定的上限。

## 7. 2 小时安排

### 0-30 分钟：填写环境和版本表

### 30-60 分钟：从官方文档提取真实命令

### 60-90 分钟：写 L1/L2 验收标准和日志模板

### 90-110 分钟：列排错树与切换条件

### 110-120 分钟：把计划讲成 3 分钟口述

## 8. 今日输出物

```text
1. 冻结后的 commit 与环境表
2. 来自官方文档的安装、L1、L2 命令
3. L1 样例推理验收记录
4. L2 小规模评测定义
5. 预算上限与切换条件
```

## 9. 过关标准

- 每一步都有输入、动作、输出和验收条件。
- 命令来自冻结 commit 的官方文档，不凭记忆拼接。
- 能区分“链路跑通”和“复现论文指标”。
- 失败时知道先查什么、何时停止、何时切换备选。
