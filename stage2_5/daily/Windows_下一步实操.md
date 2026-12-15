# Windows 下一步实操：从 CUDA 验收到真实模型

> 已有条件：WSL2 Ubuntu 24.04、RTX 3060 Laptop GPU 6 GiB、CUDA 版 PyTorch 可用。每次约 2 小时。Day 15 当前仅完成 L0 审计。

## 第 1 步：复核本地项目（先做）

在 WSL2 终端进入已经克隆的项目：

```bash
cd '/mnt/d/具身智能/embodied-intelligence-stage1'
git status -sb
git pull --ff-only origin main
~/.venvs/embodied-stage25/bin/python -m pytest stage2_5/tests -q
```

预期：工作区干净；测试全部通过。若 Git 提示有本地改动，先保存输出，不要用 `reset --hard`。若测试失败，记录首个错误原文。

## 第 2 步：Day 6 CUDA 混合精度对照

先用 10 分钟理解本题新增的 API：

| API | 输入 | 作用 |
|---|---|---|
| `torch.autocast("cuda", dtype=...)` | 设备与目标低精度 | 让适合的算子自动使用 FP16/BF16 |
| `torch.amp.GradScaler("cuda")` | CUDA 设备 | FP16 训练时缩放 loss，减少小梯度下溢 |
| `torch.cuda.synchronize()` | 无 | 等 GPU 完成，再读计时器 |
| `torch.cuda.max_memory_allocated()` | 无 | 读取本进程的峰值张量分配量，单位为字节 |

小例子：

```python
with torch.autocast("cuda", dtype=torch.float16):
    y = model(x)
print(y.dtype)
```

运行现有 Day 6 测试和新实验：

```bash
~/.venvs/embodied-stage25/bin/python -m pytest -q stage2_5/tests/test_day06_training_engineering.py
~/.venvs/embodied-stage25/bin/python -m stage2_5.labs.day06_cuda_experiments
```

本实验使用同样的初始模型和数据，分别运行 FP32、FP16、BF16；包含 3 次预热和 10 次计时训练步。FP16 使用 GradScaler，裁剪前先 `unscale_`。BF16 仅在设备报告支持时运行。`peak_allocated_mib` 是 PyTorch 张量峰值，不等于 `nvidia-smi` 显示的整个进程显存。小模型的速度差异可能被调度开销淹没；不要据一次结果判断所有模型的性能。[PyTorch AMP 示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

把三行结果和自己的解释填写到 `stage2_5/review/Day06_实验记录.md`。先预测：哪一组更快？哪一组峰值更低？运行后回答：实际是否一致，为什么？

## 第 3 步：真实视频推理的资源筛选

先完成第 2 步，再从 Day 9 资料中选一个有官方 Diffusers 示例、明确显存要求和可下载检查点的视频模型。写下检查点版本、下载大小、预计峰值显存、输出帧数与磁盘位置，再决定是否安装或下载。当前 C 盘仅约 6.46 GiB、D 盘约 54.47 GiB；先确认空间足够。任何模型的 L0 审计都不能写成 L1 推理完成。

## 第 4 步：真实策略基线

Day 15 的 Cosmos Policy 记录是 L0。审阅版本标注 LIBERO 推理需 6.8 GB，本机只有 6 GiB，当前不安排本机强行加载该检查点。下一步可以先完成一个适合本机的轻量模型 L1；Cosmos Policy 的 L1/L2 留给满足资源要求的 GPU，并保留同一份证据报告格式。

## 换机交接

每完成一步：保存实验记录，运行 `git status`，只提交本次修改，`git push origin main`。回到 Mac 后先 `git pull --ff-only origin main`。若推送被拒绝或拉取冲突，保留原始报错并停止覆盖操作。
