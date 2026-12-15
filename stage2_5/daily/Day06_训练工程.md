# Stage 2.5 Day 6：AdamW、混合精度、梯度裁剪与累积

> 今天不改模型架构，只改训练方式。每次实验只改一个变量。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 6`，观察参数名称、`.grad` 和裁剪前梯度范数，再进入训练工程实验。

## 1. 四个工具分别解决什么

| 工具 | 主要目的 | 不是什么 |
|---|---|---|
| AdamW | 自适应更新，将 weight decay 与梯度更新解耦 | 不保证不发散 |
| autocast | 让合适算子使用 fp16/bf16，节省显存并可能加速 | 不是所有算子强制低精度 |
| loss scaling | 减少 fp16 小梯度下溢为 0 | bf16 通常不依赖它 |
| gradient clipping | 限制过大梯度范数 | 不修复错误数据或过大 learning rate |
| gradient accumulation | 用多个 microbatch 模拟更大 batch | 不减少总计算量 |

## 2. 梯度累积的除法

假设累积 4 个等大 microbatch：

```text
micro loss 0 / 4 -> backward
micro loss 1 / 4 -> backward
micro loss 2 / 4 -> backward
micro loss 3 / 4 -> backward
optimizer.step()
```

如果忘记除以 4，梯度会放大 4 倍，不再等价于大 batch 的平均 loss。

## 3. 梯度裁剪的正确时机

```text
zero_grad
-> forward
-> scaled loss backward / 普通 backward
-> GradScaler.unscale_ (如果使用 fp16 scaler)
-> clip_grad_norm_
-> optimizer.step / scaler.step
-> scaler.update
```

裁剪必须看到真实尺度的梯度，不应对尚未 unscale 的梯度直接裁剪。

## 4. 作业

打开 `stage2_5/labs/day06_training_engineering.py`，完成：

```text
build_adamw_param_groups
global_grad_norm
accumulated_mse_step
```

运行：

```bash
pytest -q stage2_5/tests/test_day06_training_engineering.py
python -m stage2_5.labs.day06_training_engineering
```

## 5. 必做对照

### A. 梯度裁剪

人为把 loss 乘以大数，记录裁剪前后 global grad norm。

### B. 梯度累积

在相同初始参数和数据顺序下比较：

```text
batch=8 一次 backward
2 个 microbatch=4 累积后 step
```

比较更新后参数最大差值。

### C. 混合精度

```text
Mac CPU：先对比 fp32 和 CPU bfloat16 autocast 的 dtype/有限性
Windows CUDA：补跑 fp32、fp16+GradScaler、bf16（硬件支持时）
```

记录时间前先 warm-up，且不要由一次 CPU 耗时推断 GPU 结论。

### D. 迷你 Scaling 表

用三个 Tiny GPT 配置，记录参数量、tokens/sec、起始/结束 loss。
这只是 resource accounting，不是正式 Scaling Law 拟合。

## 6. DDP 最小理解

```text
每个进程一份模型副本
-> 每个进程处理不同 mini-batch
-> backward 期间 all-reduce 梯度
-> 每个进程得到一致更新
```

Mac 可选 CPU `gloo` 双进程理解通信；真实性能结论留给多 GPU `nccl`。

## 7. 资料

- PyTorch AMP：https://docs.pytorch.org/docs/stable/notes/amp_examples
- Gradient clipping：https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
- DDP：https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
- CS336 Systems：https://github.com/stanford-cs336/assignment2-systems

## 8. 验收

- Day 6 测试通过；
- 累积与大 batch 更新近似等价；
- 裁剪后 norm 不超过阈值；
- 混合精度结论明确标注设备；
- 填写 `stage2_5/review/Day06_实验记录.md`。
