# Stage 2.5 Day 8 实验记录

## 带练记录（先填）

- 今天新用的 API：`torch.randn_like`、`torch.full`、`nn.functional.mse_loss`；个人 API 记录未留下。
- 最高求助等级：未记录。
- 我做的单变量修改：评估时保持干净视频、时间步和噪声不变，只打乱方向条件。
- 修改前的预测：若模型有效利用方向条件，打乱条件应使噪声预测误差增大。
- 实际结果：正确条件 MSE `0.04260403`，打乱条件 MSE `0.04254594`，没有观察到预期增大。
- 明天要脱离完整答案重写的函数：未记录。


> 2026-12-15 根据已保存的 `artifacts/day08/metrics.json` 整理，保留条件对照未达预期的事实。

## 配置

```text
video/latent shape：模板 `[4, 1, 4, 16, 16]`；每个样本 `[1, 4, 16, 16]`
num_steps：100 个扩散时间步；训练迭代 501 次
conditions：`left`、`right`、`up`、`down`
model parameters：6465
device：CPU
seed：83
```

## 加噪观察

| timestep | alpha_bar | noisy 观察 | artifact |
|---:|---:|---|---|
| low（0） | 0.99989998 | 接近干净视频 | `artifacts/day08/noisy_t000.gif` |
| middle（50） | 0.52030492 | 信号与噪声混合 | `artifacts/day08/noisy_t050.gif` |
| high（99） | 0.07823432 | 噪声占主导 | `artifacts/day08/noisy_t099.gif` |

## 训练与对照

```text
pytest：2026-12-15 复测 `test_day08_video_diffusion.py`，5 passed
start loss：0.99908757
end loss：0.18230820
correct-condition MSE：0.04260403
shuffled-condition MSE：0.04254594
curve/video paths：`artifacts/day08/loss_curve.svg`、`denoise_t*.gif`、`noisy_t*.gif`、`metrics.json`
```

## 结论

能支持：toy 去噪训练 loss 下降，完整加噪、去噪与 GIF 导出路径运行成功。

不能支持：模型真正学会了方向条件。正确与打乱条件的 MSE 几乎一样，且后者略低；不能把输出视频存在当作条件控制有效的证据。

失败样例：条件打乱对照未显示预期差异；后续可检查条件嵌入是否进入模型、训练样本是否足以迫使模型利用条件，以及在固定噪声下换条件的生成差异。
