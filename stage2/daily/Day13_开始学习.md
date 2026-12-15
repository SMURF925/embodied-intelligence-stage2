# Day 13：跑通或读通一个视频生成推理

> 今日目标：优先跑通一个轻量推理；如果本机条件不允许，就读通推理 pipeline。重点是看清模型加载、prompt 输入、latent 生成、decode 输出的完整流程。

## 1. 今天要回答的问题

```text
一个视频生成推理 pipeline 包含哪些步骤？
prompt 如何进入模型？
latent 是如何逐步生成的？
哪个位置最容易加入 action conditioning？
```

## 2. 今日资料

- CogVideoX：https://github.com/THUDM/CogVideo
- Open-Sora：https://github.com/hpcaitech/Open-Sora

建议：

- 如果显存和环境允许，优先尝试 CogVideoX diffusers 版。
- 如果不能跑，就读 demo / inference 脚本。

## 3. 2 小时安排

### 0-20 分钟：选择路径

二选一：

```text
A. 跑通轻量推理
B. 读通推理脚本
```

选择标准：

- 是否有可用 GPU。
- 是否能安装依赖。
- 是否有官方 checkpoint。
- 推理脚本是否清晰。

### 20-55 分钟：模型加载

记录：

- 加载了哪些模块。
- 是否有 tokenizer / text encoder。
- 是否有 VAE。
- 是否有 transformer / DiT。
- 是否有 scheduler。

典型链路：

```text
load tokenizer
load text encoder
load video transformer
load VAE
load scheduler
```

### 55-85 分钟：prompt 到 condition

记录：

```text
prompt
-> tokenizer
-> token ids
-> text encoder
-> text embeddings
```

重点看：

- classifier-free guidance 是否使用 negative prompt。
- text embeddings 是传给 cross-attention 还是全局条件。

### 85-110 分钟：latent denoising 到 decode

典型链路：

```text
initial noise latent
-> scheduler timesteps
-> transformer predicts noise / velocity
-> scheduler update latent
-> repeat
-> VAE decode
-> video frames
```

记录：

- latent shape。
- timestep 循环。
- transformer 输入。
- VAE decode 输出。

### 110-120 分钟：标出 action conditioning 位置

最常见候选：

- prompt/text condition 旁边。
- transformer block 的 conditioning 输入。
- cross-attention 的额外 K/V。
- latent 时间维对应的 per-frame action embedding。

## 4. 今日输出物

### 4.1 推理 pipeline

```text
1. 
2. 
3. 
4. 
5. 
```

### 4.2 模块清单

| 模块 | 作用 |
|---|---|
| tokenizer |  |
| text encoder |  |
| video transformer / DiT |  |
| scheduler |  |
| VAE |  |

### 4.3 action conditioning 位置

```text
我认为最容易加 action 的位置是：
原因：
风险：
```

## 5. 今日自测

1. scheduler 在扩散推理里负责什么？
2. VAE decode 在什么时候发生？
3. text encoder 输出的是 token ids 还是 embeddings？
4. CFG 的 negative prompt 直觉是什么？
5. action condition 如果加在 prompt 里，有什么局限？

## 6. 过关标准

- 能复述视频生成推理 pipeline。
- 能解释 tokenizer、text encoder、DiT、scheduler、VAE 的分工。
- 能指出至少一个 action conditioning 改造点。
