# Day 12：Open-Sora / CogVideoX 代码结构

> 今日目标：不追求读完所有源码，只要能在代码结构里定位 3D VAE、Video DiT backbone、text cross-attention 三个关键位置。

## 1. 今天要回答的问题

```text
视频输入如何变成 latent？
latent 如何变成 spacetime tokens？
文本条件如何注入视频生成？
哪些位置最可能改造成 action conditioning？
```

## 2. 今日资料

- Open-Sora：https://github.com/hpcaitech/Open-Sora
- CogVideoX：https://github.com/THUDM/CogVideo
- Open-Sora 代码解读：https://zhuanlan.zhihu.com/p/681630040

重点浏览：

```text
opensora/models/vae
opensora/models/dit
```

## 3. 2 小时安排

### 0-25 分钟：找 VAE

目标：

```text
确认视频如何 encode 到 latent，以及 latent 如何 decode 回视频。
```

你只需要记录：

- VAE encoder 输入是什么。
- latent shape 大概是什么。
- VAE decoder 输出是什么。
- 是否有 temporal / causal / 3D conv 的迹象。

### 25-60 分钟：找 DiT backbone

目标：

```text
找到 latent tokens 进入 Transformer 的位置。
```

重点看：

- patch embedding / patchify。
- timestep embedding。
- transformer blocks。
- final projection / unpatchify。

如果代码很复杂，先写伪链路：

```text
latent video
-> patch embedding
-> add timestep/text condition
-> transformer blocks
-> predict noise / velocity
```

### 60-90 分钟：找 text condition

重点区分：

```text
self-attention：视频 token 之间互相看。
cross-attention：视频 token 查询文本 K/V。
```

记录：

- 文本由哪个 encoder 产生 embedding。
- 文本 embedding 如何传进 DiT。
- 是 cross-attention、AdaLN 条件，还是其他方式。

### 90-115 分钟：找 action conditioning 候选点

你今天要标出至少 3 个可能改造位置：

1. 全局 condition：把 action embedding 和 timestep/text embedding 融合。
2. cross-attention：把 action tokens 作为 K/V 供视频 token 查询。
3. 时间对齐：把每段 video latent 对应的动作 embedding 加进去。

### 115-120 分钟：今日收束

写一句：

```text
代码阅读的目标不是看懂每行，而是定位数据流和可改造接口。
```

## 4. 今日输出物

### 4.1 代码数据流图

```text
raw video / prompt
-> 
-> 
-> 
-> output video
```

### 4.2 三个关键模块

| 模块 | 在代码里大概负责什么 | 我看到的线索 |
|---|---|---|
| VAE |  |  |
| DiT backbone |  |  |
| text condition |  |  |

### 4.3 action conditioning 改造点

```text
我认为可以改的位置：
1. 
2. 
3. 
```

## 5. 今日自测

1. VAE 和 DiT backbone 分别负责什么？
2. patch embedding 和 VAE encode 是同一件事吗？
3. text cross-attention 的 Q/K/V 分别来自哪里？
4. 如果加入动作条件，最简单的注入方式是什么？
5. 哪种注入方式最适合学习 `(o_t,a_t)->o_(t+1)`？

## 6. 过关标准

- 能画出视频生成代码的数据流。
- 能定位 VAE、DiT、text condition。
- 能说出 3 个 action conditioning 改造位置。
