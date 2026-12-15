# Day 10：DiT 到视频 DiT

> 今日目标：理解图片 DiT 和视频 DiT 的输入差别，重点看 3D VAE、spacetime patch embedding、text cross-attention 三件事。

## 1. 今天要回答的问题

```text
图片 DiT 的 patch token 是什么？
视频 DiT 的 spacetime patch token 是什么？
3D VAE 为什么能降低视频生成成本？
文本条件通常怎样注入视频生成模型？
```

## 2. 今日资料

- Open-Sora：https://github.com/hpcaitech/Open-Sora
- Open-Sora 代码解读：https://zhuanlan.zhihu.com/p/681630040
- CogVideoX：https://github.com/THUDM/CogVideo

代码浏览重点：

- `opensora/models/vae`
- `opensora/models/dit`

## 3. 2 小时安排

### 0-30 分钟：图片 DiT

图片 latent：

```text
z: [C, H, W]
```

切成 patch：

```text
patches -> tokens -> Transformer
```

直觉：

```text
每个 token 对应图片 latent 中的一小块空间区域。
```

### 30-65 分钟：视频 DiT

视频 latent：

```text
z: [C, T, H, W]
```

相比图片，多了时间维 `T`。

spacetime patch：

```text
不是只切 H x W，
而是在 T x H x W 上切小块。
```

直觉：

```text
一个 token 可以代表一小段时间 + 一小块空间。
```

例子：

```text
视频：16 帧，每帧 64 x 64 latent
patch：2 帧 x 4 x 4
一个 token 覆盖连续 2 帧里的一个空间区域
```

### 65-90 分钟：3D VAE

为什么需要 VAE：

```text
直接在像素空间生成视频太贵。
```

2D VAE：

```text
压缩单张图片的空间维度。
```

3D VAE：

```text
同时压缩时间和空间，把视频变成更小的 latent video。
```

链路：

```text
原始视频
-> 3D VAE encoder
-> latent video
-> diffusion / DiT 在 latent 上生成
-> 3D VAE decoder
-> 输出视频
```

### 90-110 分钟：文本 cross-attention

文本条件：

```text
prompt -> text encoder -> text embeddings
```

视频 token：

```text
video latent patches -> video tokens
```

cross-attention 直觉：

```text
视频 token 作为 query，文本 embeddings 作为 key/value，
让视频生成过程知道哪些画面内容应该符合文本指令。
```

注意：

```text
self-attention：视频 token 之间互相看。
cross-attention：视频 token 去看文本条件。
```

### 110-120 分钟：联系 action conditioning

视频 DiT 改成 WAM 的一个自然问题：

```text
动作条件应该注入哪里？
```

可能位置：

- 和 timestep/text embedding 融合成 conditioning vector。
- 作为 action tokens，用 cross-attention 注入。
- 作为时间对齐的 action embeddings，和每帧/每段 latent 对齐。

这和第一阶段的 action conditioning 直接相连。

## 4. 今日输出物

### 4.1 图片 DiT vs 视频 DiT

| 项目 | 图片 DiT | 视频 DiT |
|---|---|---|
| 输入 latent |  |  |
| patch 维度 |  |  |
| token 表示 |  |  |
| 主要难点 |  |  |

### 4.2 3D VAE 链路

```text
原始视频
-> 
-> 
-> 
-> 输出视频
```

### 4.3 self-attention / cross-attention

```text
self-attention：
cross-attention：
```

### 4.4 action conditioning 思考

```text
如果我要把视频 DiT 改成 WAM，我会考虑把 action 注入到：
原因：
```

## 5. 今日自测

1. 图片 latent 和视频 latent 的 shape 差别是什么？
2. spacetime patch 和 image patch 的区别是什么？
3. 3D VAE 为什么能降低视频生成成本？
4. self-attention 和 cross-attention 的区别是什么？
5. action conditioning 可以放在哪些位置？

## 6. 过关标准

- 能说出视频 latent 的 `[C,T,H,W]` 结构。
- 能解释 spacetime patch。
- 能画出 3D VAE encode/decode 链路。
- 能区分 self-attention 和 text cross-attention。
- 能提出至少 2 种 action 注入方式。
