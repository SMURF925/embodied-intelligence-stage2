# Stage 2.5 Day 7：视频张量、3D 压缩与 Spacetime Patch

> 今天只处理张量和压缩，不做 diffusion。Mac CPU 可完成全部必做项。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 7`，先看五维视频的 `reshape/permute` 和 Conv3d 输出 shape。

## 1. 视频张量

```text
[B,C,T,H,W]
B：batch
C：颜色通道
T：帧数
H/W：高度和宽度
```

不要把 `T` 当成 batch，也不要把 PyTorch Conv3d 的输入写成 `[B,T,C,H,W]`。

## 2. Spacetime Patch 手算

输入 `[1,3,8,32,32]`，patch 为 `(2,8,8)`：

```text
时间 patch 数 = 8 / 2 = 4
高度 patch 数 = 32 / 8 = 4
宽度 patch 数 = 32 / 8 = 4
token 数 = 4 * 4 * 4 = 64
每个 token 维度 = 3 * 2 * 8 * 8 = 384
```

手算后再用代码验证。

## 3. 3D Autoencoder 的作用

```text
video [B,C,T,H,W]
-> encoder
-> latent [B,C_latent,T',H',W']
-> decoder
-> reconstruction [B,C,T,H,W]
```

小型网络只用于理解 shape 和 reconstruction loss，不代表真实视频 VAE 质量。

## 4. 作业

打开 `stage2_5/labs/day07_video_patch.py`，完成：

```text
make_moving_square_video
patchify_3d
unpatchify_3d
TinyVideoAutoencoder.forward
```

运行：

```bash
pytest -q stage2_5/tests/test_day07_video_patch.py
python -m stage2_5.labs.day07_video_patch
```

## 5. 必做实验

- 保存移动方块原视频；
- 验证 patchify/unpatchify 误差为 0；
- 比较 patch `(1,4,4)`、`(2,8,8)`、`(4,8,8)` 的 token 数；
- 训练小 autoencoder，记录起始/结束 MSE 和 latent 压缩比；
- 保存原视频、重建视频和一组差分帧。

## 6. 资料

- PyTorch Conv3d：https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv3d.html
- Sora 技术报告：https://openai.com/index/video-generation-models-as-world-simulators/
- Cosmos：https://arxiv.org/abs/2501.03575

## 7. 验收

- Day 7 测试通过；
- patch round trip 完全等价；
- 有 shape 表、压缩比、MSE 和视频产物；
- 填写 `stage2_5/review/Day07_实验记录.md`。
