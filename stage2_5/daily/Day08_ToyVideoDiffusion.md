# Stage 2.5 Day 8：Toy Video Diffusion 与文本条件

> 今天在 Day 7 的视频 latent 上加噪并训练一个小型去噪器。条件用离散方向 ID 代替大型文本编码器。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 8`，先理解 `linspace/cumprod`、按 timestep 取值、reshape 广播和 `randperm`。

## 1. 前向加噪

```text
noisy = sqrt(alpha_bar[t]) * clean
      + sqrt(1 - alpha_bar[t]) * noise
```

- `t` 小：保留较多 clean；
- `t` 大：噪声占比更高；
- 训练目标：给定 noisy、t 和 condition，预测当初加入的 noise。

## 2. 条件注入

本实验用四个方向代替文本：

```text
0 = left
1 = right
2 = up
3 = down
```

`condition_embedding` 输出 `[B,D]`，扩展为 `[B,D,1,1,1]`，再与 video latent 在 channel 维拼接。

## 3. 关键对照：Condition Shuffle

评估时保持 noisy latent 和 t 不变，只打乱 condition。如果模型真的使用条件，
打乱后的去噪 MSE 或生成方向应该变差。

如果条件没有影响，不能立即断言“条件生成无效”；也可能是数据中不需要条件就能预测、模型未训好或注入方式太弱。

## 4. 作业

打开 `stage2_5/labs/day08_video_diffusion.py`，完成：

```text
linear_beta_schedule
q_sample
ConditionalVideoDenoiser.forward
shuffle_conditions
```

运行：

```bash
pytest -q stage2_5/tests/test_day08_video_diffusion.py
python -m stage2_5.labs.day08_video_diffusion
```

## 5. 必做实验

- 保存低/中/高 t 的 noisy video；
- 记录训练 loss 曲线；
- 固定 noise 和 seed，比较正确 condition 与 shuffled condition；
- 保存去噪过程的若干中间帧；
- 明确写出本 toy 实验不等于 CogVideoX/Sora 质量。

## 6. 资料

- DDPM 论文：https://arxiv.org/abs/2006.11239
- Diffusers 调度器：https://huggingface.co/docs/diffusers/api/schedulers/overview
- Diffusers 训练入门：https://huggingface.co/docs/diffusers/tutorials/basic_training

## 7. 验收

- Day 8 测试通过；
- loss 下降且无 NaN/inf；
- condition shuffle 使用同一批 noise 和 timestep；
- 有正确/打乱条件对照和可视化；
- 填写 `stage2_5/review/Day08_实验记录.md`。
