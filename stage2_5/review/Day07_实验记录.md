# Stage 2.5 Day 7 实验记录

## 带练记录（先填）

- 今天新用的 API：实验代码使用 `reshape`、`permute` 做张量分块与还原；具体个人记录未留下。
- 最高求助等级：未记录。
- 我做的单变量修改：对照三种时空 patch 大小。
- 修改前的预测：patch 越大，token 数越少、每个 token 包含的数值越多。
- 实际结果：token 数为 `512 → 64 → 32`，token 维度为 `16 → 128 → 256`。
- 明天要脱离完整答案重写的函数：未记录。


> 2026-12-15 根据已保存的 `artifacts/day07/metrics.json` 整理，未补造个人学习细节。

## Shape 与 Patch

```text
video：`[1, 1, 8, 32, 32]`
patch size：见下表
tokens：见下表
round-trip max error：三组均为 `0.0`
latent：`[1, 4, 4, 16, 16]`
reconstruction：`[1, 1, 8, 32, 32]`
```

| patch | token count | token dim |
|---|---:|---:|
| (1,4,4) | 512 | 16 |
| (2,8,8) | 64 | 128 |
| (4,8,8) | 32 | 256 |

## Autoencoder

```text
start MSE：`0.24610430`
end MSE：`3.5747e-08`
compression ratio：latent 元素数 / 输入元素数 = `0.5`；按元素数为 `2:1` 压缩
artifact paths：`artifacts/day07/original.gif`、`reconstruction.gif`、`difference_x4.gif`、`metrics.json`
pytest：2026-12-15 复测 `test_day07_video_patch.py`，4 passed
```

## 结论

能支持：patch/unpatch 在这些配置下可无损还原张量；toy autoencoder 在本次小数据上大幅降低 MSE。

不能支持：其他数据上的重建质量、真实视频的感知质量，或更大 patch 一定更好。

失败案例：本次测试无失败；此前教学中曾澄清 MSE 是逐元素平方误差的平均，不直接等同于视觉质量。
