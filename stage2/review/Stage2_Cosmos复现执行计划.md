# Stage 2：Cosmos Policy 复现执行计划

> 计划版本：2026-11-07  
> 目标：先完成 LIBERO 官方 checkpoint 的 L1 样例推理，再完成一个任务的小规模 L2 评测。

## 2026-12-12 魔搭 A10 实际进度与续做入口

这是上次会话的记录，不代表当前云端实例的文件仍在。魔搭 DSW-GPU 已实测 NVIDIA A10 23028 MiB、Ubuntu 22.04、Python 3.12.13，Docker CLI 存在但 daemon 不可连接。已在 `/mnt/workspace/cosmos-policy` 克隆官方仓库，commit 为 `18a2accadf4e7a3531e56754102af5a24d2316da`；`/mnt/workspace/cosmos-bootstrap` 内安装 `uv 0.8.12`，并通过 uv 安装 Python 3.10.18。**这些只完成了阶段 A 的部分准备，不是 B 的环境烟雾测试。**

官方 [README（固定 commit）](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/README.md) 的 Quick Start 使用 `nvidia/Cosmos-Policy-LIBERO-Predict2-2B`、`libero_dataset_statistics.json`、`libero_t5_embeddings.pkl` 和仓库自带的 `sample_libero_10_observation.pkl`；它与基础 `nvidia/Cosmos-Predict2-2B-Video2World` **不是同一个 checkpoint**。官方 [SETUP.md](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/SETUP.md) 推荐 Docker，但此实例无法连接 Docker daemon，因此目前走 Python 3.10 + uv 的非 Docker 尝试，尚不能声称与官方容器环境等价。

上次执行 `uv sync --extra cu128 --group libero --python 3.10`，第一次在 `tensorboard` wheel 解压处失败，之后在 `natten` 和 `flash-attn` wheel 解压处失败。系统盘 `/tmp` 当时仍有约 357 GiB 可用，文件句柄上限 6000000；同时实测 PyPI 20 秒超时、GitHub release 1 MiB range 请求 30 秒只收 5590 字节。日志中的 `I/O operation failed during extraction` **不能单独证明磁盘损坏**；网络超时/不完整下载是更值得先核查的方向。保留原 uv 缓存和 `.venv`，不要盲目清空或混用 `cu128`/`cu130`。

当前状态：没有成功的 `uv sync`、没有导入 `cosmos_policy` 的证据、没有下载 LIBERO 专用 checkpoint、没有跑 Quick Start 或仿真。Hugging Face 基础 Video2World 模型的访问授权不等于已验证 LIBERO checkpoint 下载。先做只读预检，再决定是否重试安装：

```bash
cd /mnt/workspace/cosmos-policy
git rev-parse HEAD
ls -ld .venv /mnt/workspace/cosmos-bootstrap/bin/uv /mnt/workspace/.uv/python/cpython-3.10.18-linux-x86_64-gnu/bin/python3.10
df -h /tmp /mnt/workspace
curl -sS -o /dev/null -w 'Aliyun PyPI mirror: HTTP %{http_code}, %{time_total}s\n' --max-time 15 https://mirrors.cloud.aliyuncs.com/pypi/simple/trove-classifiers/
curl -sS -L --range 0-65535 -o /dev/null -w 'GitHub wheel: HTTP %{http_code}, %{size_download} bytes, %{time_total}s\n' --max-time 20 'https://github.com/nvidia-cosmos/cosmos-dependencies/releases/download/v1.2.0/flash_attn-2.7.3%2Bcu128.torch27-cp310-cp310-linux_x86_64.whl'
```

若实例文件不在，先确认 `/mnt/workspace` 是否挂载了同一持久化空间；不要依据旧日志直接重装。若镜像连通但 GitHub 大 wheel 仍超时，先解决**云端实例到 GitHub release 的下载路径**，而非反复调换 Python 包版本。`UV_DEFAULT_INDEX` 指向 PyPI 镜像只影响普通索引，不能代替官方 `pyproject.toml` 中指向 GitHub release 的 CUDA 专用 wheel。CogVideoX 使用原 notebook 的预装 Python；Cosmos Policy 使用仓库独立 `.venv`，两项推理在同一张 A10 上顺序运行。

## 1. 执行契约

```text
主方案：Cosmos Policy LIBERO
本机：代码阅读、配置提取、命令核对、日志整理
云端：CUDA 推理、显存测量、LIBERO rollout
最低目标：L1-A 动作样例推理
完整 L1：L1-B 官方 Quick Start
进阶目标：L2 小规模固定评测
```

不做：从头训练、完整论文 L3、Best-of-N Planning、DreamZero 多 GPU 自托管、真实机器人验收。

## 2. 执行前环境表

| 项目 | 计划值 | 实际值 |
|---|---|---|
| 操作系统 | Ubuntu，按冻结 commit 的官方文档 |  |
| GPU | NVIDIA，建议 12–16 GB 或以上 |  |
| Driver/CUDA | 按官方环境锁定 |  |
| Python | 3.10 路径 |  |
| 环境 | 官方 Docker + `uv` |  |
| 仓库 commit | 执行当天记录 hash |  |
| checkpoint | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` |  |
| config | 与 checkpoint 对应的 LIBERO inference config |  |
| Dataset Statistics | 与 checkpoint 对应 |  |
| L1 seed | `42` |  |
| L2 seeds | `[42, 43, 44]` |  |
| 排错时间上限 | TBD，执行前填写 |  |
| 云端费用上限 | TBD，租用前填写 |  |

## 3. 阶段 A：冻结代码与文档

- [ ] 克隆官方仓库；
- [ ] 记录 commit hash；
- [ ] 保存该 commit 对应的 README、`SETUP.md` 和 `LIBERO.md`；
- [ ] 确认 checkpoint、配置、Dataset Statistics、样例 Observation 和评测入口；
- [ ] 不混用其他 commit 或博客中的命令。

验收：能从冻结版本中定位模型加载、配置、样例和评测入口。

## 4. 阶段 B：环境烟雾测试

- [ ] Python 能启动；
- [ ] PyTorch 能导入；
- [ ] `cosmos_policy` 能导入；
- [ ] CUDA 可用；
- [ ] GPU 型号可读取；
- [ ] 保存 Python/PyTorch/CUDA/Driver/GPU 信息。

验收：基础运行环境通过。注意：这一步不验证 checkpoint、配置、统计量和输入。

## 5. 阶段 C：L1 样例推理

### L1-A：动作路径

- [ ] 加载官方 checkpoint；
- [ ] 加载对应配置和 Dataset Statistics；
- [ ] 输入官方样例 Observation 与任务描述；
- [ ] 得到 Action Chunk；
- [ ] 保存 shape、dtype、min/max、NaN/inf；
- [ ] 排除全零、恒定和全部边界饱和；
- [ ] 检查反归一化动作范围；
- [ ] 更换 Observation 后确认输出会变化；
- [ ] 固定 seed 复跑一次。

### L1-B：完整 Quick Start

- [ ] 保存 Action Chunk；
- [ ] 保存 future primary image；
- [ ] 保存 future wrist image；
- [ ] 保存 value prediction；
- [ ] 记录峰值显存；
- [ ] GPU 同步后记录真实推理时间；
- [ ] 保存完整终端日志。

## 6. 阶段 D：L2 LIBERO 小规模评测

### L2-A：链路预检

```text
1 个固定任务 × seed 42 × 10 episodes
```

### L2-B：正式小规模结果

```text
1 个固定任务 × seeds [42,43,44] × 每个 10 episodes
= 30 episodes
```

- [ ] 使用环境返回的 success；
- [ ] 记录各 seed 的成功数和成功率；
- [ ] 记录总体成功数与总体成功率；
- [ ] 固定 checkpoint、环境版本、Action Chunk 和 open-loop steps；
- [ ] 保存失败 episode 日志；
- [ ] 复跑后检查结果是否接近。

## 7. 阶段 E：失败分析

每个失败 episode 至少归入一类：

| 类型 | 观察证据 |
|---|---|
| 感知错误 | 对象、颜色、位置或相机理解错误 |
| 动作错误 | 方向、幅度、gripper、chunk 不合适 |
| 闭环错误 | 出现偏差后没有根据新观察纠正 |

如有 future/value，还要比较预测未来、value 与真实执行结果是否一致。

## 8. 标准日志模板

```text
日期：
commit：
OS / Python / PyTorch：
GPU / Driver / CUDA：
checkpoint / revision：
config：
Dataset Statistics：
seed：
完整命令：
输入任务与 Observation 摘要：
Action shape / dtype / min / max / NaN / inf：
Future images：
Value：
峰值显存：
同步后的推理耗时：
成功率：
失败分类与现象：
下一步只改一个变量：
```

## 9. 排错树

```text
版本/路径
→ 环境
→ 输入
→ 归一化
→ 模型配置
→ 性能参数
```

全零动作专项：

```text
Checkpoint 真正加载？
→ Config 对应？
→ Dataset Statistics 正确？
→ Observation 非零且 shape 正确？
→ 反归一化或裁剪正确？
→ 最后再检查推理参数
```

未来图像方向或颜色异常时，先查 flip、camera mapping、HWC/CHW、RGB/BGR 和预处理，不先怀疑权重。

## 10. Stop Rule 与备选

满足任一条件，保存证据并停止 Cosmos 排错：

- GPU/CUDA/显存不满足官方最低条件；
- checkpoint、配置、统计文件或 LIBERO 资源持续不可用；
- 固定 commit 的干净环境重建两次后仍出现同一阻塞；
- 达到排错时间上限；
- 达到云端费用上限。

备选：iVideoGPT 64×64 action-conditioned 下游 checkpoint；不能用 action-free checkpoint 验收动作条件 rollout。

