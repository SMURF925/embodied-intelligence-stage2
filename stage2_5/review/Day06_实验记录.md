# Stage 2.5 Day 6 实验记录

## Windows / WSL2 CUDA 实测（2026-12-03 记录）

用户在 WSL2 Ubuntu 中运行：

```bash
~/.venvs/embodied-stage25/bin/python -m stage2_5.labs.day06_cuda_experiments
```

设备为 NVIDIA GeForce RTX 3060 Laptop GPU（6 GiB）；PyTorch 2.12.1+cu126；`torch.cuda.is_bf16_supported() == True`。脚本对同一初始模型和数据分别运行 3 次预热、10 次计时训练步。FP16 使用 GradScaler，梯度裁剪前先 `unscale_`。

| mode | output dtype | 首个 loss | 最后 loss | finite | 每步耗时 | PyTorch 张量峰值显存 |
|---|---|---:|---:|---|---:|---:|
| FP32 | float32 | 0.898449 | 0.570149 | True | 1.383 ms | 35.3 MiB |
| FP16 | float16 | 0.898449 | 0.570149 | True | 2.155 ms | 33.5 MiB |
| BF16 | bfloat16 | 0.898443 | 0.570145 | True | 1.592 ms | 33.5 MiB |

本次观测：FP32 最快；FP16/BF16 的张量峰值显存各少 1.8 MiB（约 5.1%）；FP16 每步耗时比 FP32 多约 56%。三组最后的 loss 接近且均有限。小模型只有 10 次计时步，混合精度的额外处理开销和计时波动会影响比较，不能据此推广到大模型；`max_memory_allocated` 不等于 `nvidia-smi` 显示的进程总显存。原有 Day 6 其他模板项目仍待单独填写。

## 带练记录（先填）

- 今天新用的 API：`named_parameters`、`torch.linalg.vector_norm`、`clip_grad_norm_`、`torch.autocast`、CUDA `GradScaler`。
- 最高求助等级：未记录。
- 我做的单变量修改：裁剪/不裁剪、整批/两次累积、FP32/BF16；CUDA 对照另有 FP16。
- 修改前的预测：梯度裁剪应限制范数；等大小 micro-batch 的平均梯度应接近整批。
- 实际结果：裁剪后范数约 `0.5`；累积与整批参数最大差 `3.7e-9`。
- 明天要脱离完整答案重写的函数：未记录。


> 2026-12-15 整理此前 CPU 与 Windows/WSL2 CUDA 实验；个人求助等级和重写记录未补造。

## 1. 环境

```text
device：Mac CPU；另有 Windows/WSL2 RTX 3060 Laptop GPU CUDA 对照
dtype：FP32、CPU BF16；CUDA 对照含 FP16
PyTorch：Mac 2.15.0；Windows 2.12.1+cu126
```

## 2. AdamW 分组

decay 参数：可训练的矩阵类参数（`ndim >= 2`）。

no-decay 参数：bias 与 norm scale 等一维参数（`ndim < 2`）。

为什么 bias/norm 不 decay：它们是偏置或缩放量，不宜按权重矩阵同样方式收缩。

## 3. 裁剪与累积

| 实验 | 裁剪前 norm | 裁剪后 norm | 参数最大差值 |
|---|---:|---:|---:|
| clipping | 526657.625 | 0.49999997 | N/A |
| full batch vs accumulation | 2.08181524（整批） | 2.08181500（累积） | 0.0000000037 |

## 4. 混合精度

| device | mode | output dtype | finite | time | peak memory |
|---|---|---|---|---:|---:|
| CPU | fp32 | torch.float32 | 是 | 0.00006056 s/次 | 未测 |
| CPU | autocast BF16 | torch.bfloat16 | 是 | 0.00014140 s/次 | 未测 |

本次 CPU 两组输出最大绝对差 `0.00389546`；计时依赖设备和运行规模，不外推 GPU 速度。Windows/WSL2 CUDA 的显存与训练耗时对照见文首表格。

## 5. 迷你 Scaling 表

| config | parameters | tokens/sec | start loss | end loss |
|---|---:|---:|---:|---:|
| small | 4336 | 17987.49 | 14.87398 | 9.61624 |
| medium | 27520 | 26872.88 | 30.51561 | 6.76270 |
| large | 87984 | 16395.34 | 41.36369 | 5.12305 |

## 6. 结论

实验能支持：裁剪限制梯度范数；等大小 micro-batch 的正确归一化累积接近整批更新；CPU BF16 与 FP32 输出有限且接近。2026-12-15 复测 `test_day06_training_engineering.py`：5 passed。

设备限制下不能支持：由一次小模型 CPU/RTX 3060 实验推断所有 GPU 的混合精度速度；由随机目标上的小型 loss 表拟合正式 Scaling Law。

失败记录：无当前测试失败；CPU BF16 本次比 FP32 慢，属于观察结果而非实验未完成。
