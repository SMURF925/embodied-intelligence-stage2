# Day 12：Open-Sora / CogVideoX 代码结构学习笔记

> 完成日期：2026-09-22  
> 主题：定位 VAE、Video DiT、文本条件与 Action Conditioning 改造接口

## 1. 今天的目标

- 不逐行阅读全部源码，而是沿输入、shape、模块和输出追踪数据流。
- 区分 VAE encode、patch embedding、DiT、unpatchify 和 VAE decode。
- 能从源码线索判断 VAE 是否联合压缩时间。
- 能定位 diffusion timestep、文本条件和 Transformer blocks。
- 能指出三种 action conditioning 改造位置。

## 2. 阅读陌生视频生成代码的方法

优先回答四个问题：

```text
输入是什么？
调用了哪个模块？
shape 怎样变化？
输出交给了谁？
```

推荐从推理 pipeline 或模型 `forward` 入口开始，先画伪数据流，再进入具体层。文件夹名只能提供线索，不能代替对运算和 shape 的检查。

## 3. 完整代码数据流

```text
文本路径：
prompt
→ tokenizer
→ token IDs
→ Text Encoder
→ text embeddings
→ text projection
┐
│
├→ Video DiT 条件融合
│
视频路径：
raw video
→ VAE encode
→ clean latent z₀
→ 按 diffusion timestep 加噪得到 xₜ
→ spacetime patch embedding
→ video tokens
→ Video DiT 预测噪声 / velocity / 其他训练目标
→ final projection
→ unpatchify 为 latent-shaped prediction
→ scheduler 更新当前 latent
↺ 重复多步去噪
→ 最终生成 latent
→ VAE decode
→ output video
```

训练时通常已知干净 latent 并随机选择 diffusion timestep；推理时从噪声开始反复调用 DiT 和 scheduler。

## 4. 定位 VAE

### 4.1 核心接口

```text
VAE encode：像素视频 → 压缩 latent
[B,3,T₀,H₀,W₀] → [B,C,T,H,W]

VAE decode：latent → 像素视频
[B,C,T,H,W] → [B,3,T₀,H₀,W₀]
```

具体仓库也可能使用 `[B,T,C,H,W]`，所以要检查 `permute`、`rearrange` 和注释。

VAE encoder 可能先输出分布参数：

```text
encoder → mean/logvar → posterior.sample() 或 mode() → latent z
```

常见搜索词：

```text
encode / decode
latent_dist / posterior / DiagonalGaussianDistribution
z_channels / scale_factor
```

### 4.2 判断是否压缩时间

不能因为模块位于 `vae` 文件夹就断言它是 3D VAE。需要观察：

- 输入和输出的 `T` 是否减小；
- 是否使用 `Conv3d`、`CausalConv3d`；
- 是否存在 temporal downsampling；
- 是否有 time compression ratio；
- 是否存在明确的跨帧联合计算。

若代码把 `B` 和 `T` 合并后使用 `Conv2d` 逐帧处理，通常主要压缩空间，不足以证明它在 VAE 内压缩了时间。

当前 Open-Sora 主分支在 `opensora/models` 中包含 `vae`、`dc_ae`、`hunyuan_vae` 等实现，其中 `vae/autoencoder_2d.py` 明确使用 2D 卷积；CogVideoX SAT 代码则在 `sat/vae_modules` 中放置 autoencoder 相关实现。[Open-Sora models](https://github.com/hpcaitech/Open-Sora/tree/main/opensora/models)、[CogVideoX VAE modules](https://github.com/zai-org/CogVideo/tree/main/sat/vae_modules)

## 5. VAE Encode 与 Patch Embedding

```text
VAE encode：
像素视频 → 学习到的有损压缩 latent
[B,3,T₀,H₀,W₀] → [B,C,T,H,W]

Patch embedding：
latent → 切块、展平、线性投影后的 Transformer tokens
[B,C,T,H,W] → [B,N,d_model]
```

Unpatchify 只能把 token 输出重新排列成 latent 网格；真正返回像素空间仍需要 VAE decoder。

## 6. 定位 Video DiT Backbone

优先寻找五个锚点：

```text
latent 输入
→ patch embedding
→ diffusion timestep / conditions
→ Transformer blocks
→ final projection / unpatchify
```

典型入口：

```python
forward(x, timesteps, context)
```

- `x`：当前扩散步骤的带噪 latent `x_t`。
- `timesteps`：扩散噪声时间步，表示当前噪声强度。
- `context`：文本等外部条件。

需要区分：视频维度 `T` 是帧或 latent 时间位置；diffusion `timesteps` 是去噪过程的位置。

Patch 大小为 `[p_t,p_h,p_w]` 时：

```text
N = (T/p_t) × (H/p_h) × (W/p_w)
```

例子：输入 `[B,16,4,64,64]`，顺序为 `[B,T,C,H,W]`，patch 为 `[2,4,4]`，则 token 数是 `8×16×16=2048`。

CogVideoX SAT 源码能看到 `patch_embed_config`、`patch_size`、`time_embed`、`AdaLN`、`final_layer` 以及 `rope_T/H/W`。当前 Open-Sora 使用 MMDiT 风格的 `img_in`、`time_in`、`txt_in`、double/single-stream blocks 和 `final_layer`。[CogVideoX DiT](https://github.com/zai-org/CogVideo/blob/main/sat/dit_video_concat.py)、[Open-Sora MMDiT](https://github.com/hpcaitech/Open-Sora/blob/main/opensora/models/mmdit/model.py)

## 7. 定位文本条件

文本路径不包含 spacetime patch embedding：

```text
prompt
→ tokenizer
→ token IDs
→ Text Encoder
→ text embeddings [B,M,d_text]
→ projection
→ DiT 条件模块
```

常见注入方式：

1. **标准 cross-attention**：视频 Q 查询文本 K/V，权重矩阵形状为 `[N,M]`，输出数量由视频 Query 数量 `N` 决定。
2. **Joint attention / MMDiT**：文本流和视频流先分别投影，再交互或拼接进入共同 blocks。
3. **全局条件 / AdaLN**：将 pooled text vector 与 timestep 条件融合，产生 scale、shift 或 gate。

如果源码没有 `CrossAttention` 类，需要继续追踪：

```text
context / txt / encoder_hidden_states / encoder_outputs
→ text projection
→ 是否与视频 tokens 拼接
→ 是否进入 double/single-stream blocks
→ 是否加入 timestep vector
→ 是否产生 AdaLN 的 scale/shift
```

## 8. 三种 Action Conditioning 改造位置

### 8.1 全局条件向量

```text
action → Action Encoder → action vector
→ 与 timestep/text global vector 融合
→ AdaLN 调节 Transformer blocks
```

通常改动最小，但时间粒度较粗。

### 8.2 Action Tokens

```text
action sequence → action tokens
→ 作为 K/V 供视频 Q 查询
```

或者将文本、动作和视频 tokens 送入 joint attention。需要同时处理 attention mask、位置编码、模态类型和计算成本。

### 8.3 时间对齐的 Action Embeddings

将每个 `a_t` 加入对应帧或 spacetime chunk，使模型直接学习：

```text
(o_t,a_t) → o_(t+1)
```

如果一个视频 token 覆盖多帧，动作也需要按相同时间 chunk 编码或聚合。训练数据必须正确同步 `o_t、a_t、o_(t+1)`，动作值还必须对应真实机器人动作空间。

## 9. 今日自测修正版

1. 文本经 tokenizer、text encoder 和 projection 形成条件；视频经 VAE encode、加噪和 patch embedding 形成 tokens；DiT 多步预测并由 scheduler 更新 latent，最后 VAE decode 得到视频。
2. VAE encode 将像素视频压缩到 latent；patch embedding 将 latent 转为 tokens。判断时间压缩应检查 `T` 变化、3D/causal convolution、temporal downsampling 或其他跨帧运算。
3. `x` 是带噪 latent，`timesteps` 是扩散噪声步骤，`context` 是文本等条件；扩散 timestep 不等于视频时间维 `T`。
4. 标准 cross-attention 是视频 Q、文本 K/V；若没有对应类名，则追踪 `context/txt` 的投影、拼接、joint blocks 或 AdaLN 路径。
5. 动作可注入全局条件、action tokens 或时间对齐 embeddings；全局条件通常改动最小，时间对齐最适合学习动作造成的下一状态。

## 10. 今日 5 句话

1. 阅读视频生成源码应先追踪输入、shape、模块和输出，而不是试图一次看懂所有实现细节。
2. VAE encode 把像素视频压缩为 latent，patch embedding 再把 latent 切分和投影为 Transformer tokens。
3. Video DiT 的 diffusion timestep 表示噪声阶段，不是视频的帧时间维度 `T`。
4. 文本可能通过标准 cross-attention、joint attention 或全局 AdaLN 条件注入，不能只搜索 `CrossAttention` 类名。
5. Action conditioning 可以放入全局条件、Attention context 或时间对齐的视频 tokens，其中时间对齐最利于学习动作与状态变化的关系。

## 11. 需要复习的薄弱点

### 11.1 VAE Encode 与 Patch Embedding

最终自测中将问题回答成了 encode/decode 区别。需要固定：

```text
VAE encode：pixels → latent
Patch embedding：latent → tokens
```

### 11.2 完整扩散推理包含循环

DiT、unpatchify 和 scheduler 会重复多步更新 latent，最终 latent 才交给 VAE decoder；不是只调用一次 DiT 就直接 decode。

### 11.3 Underflow / Overflow 定义仍不精确

```text
Underflow：绝对值太小，低精度无法表示，可能舍入为 0。
Overflow：绝对值太大，超出范围，可能变为 inf 并导致 NaN。
```

已经掌握 Loss Scaling 主要防 underflow，以及 unscale 用于恢复真实梯度。

### 11.4 Causal Mask 的 Softmax 因果链仍不牢固

```text
未来 score 设为 -inf
→ exp(-inf)=0
→ 未来项不贡献 softmax 分母
→ 未来权重严格为 0
→ 合法位置在剩余分母上重新归一化，总和为 1
```

### 11.5 Exposure Bias 已基本恢复

训练使用真实历史、推理使用自身生成历史造成分布差异；Self-Forcing 在训练时引入模型自己的 rollout 历史。

## 12. 过关判断

Day 12 基本过关。已经能定位 VAE、DiT、文本条件与三个动作改造接口，也能区分视频时间和扩散 timestep；需要继续加强 VAE encode 与 patch embedding 的精确边界，并在历史复习中继续抽查数值 underflow/overflow 和 causal mask 的完整 softmax 因果链。
