# Day 10：从图片 DiT 到视频 DiT 学习笔记

> 完成日期：2026-09-21  
> 主题：图片 patch、spacetime patch、3D VAE、文本 Cross-Attention 与 Action Conditioning

## 1. 今天的目标

- 理解图片 latent 和视频 latent 的形状差异。
- 掌握 image patch 与 spacetime patch 的 token 数量和维度计算。
- 理解 3D VAE 如何降低视频 DiT 的成本。
- 区分视频 self-attention 与文本 cross-attention。
- 掌握三种 action conditioning 注入方式。

## 2. 图片如何进入 DiT

```text
原始图片 [3,H₀,W₀]
→ VAE Encoder
→ 图片 latent z [C,H,W]
→ 二维 patchify
→ patch tokens [N,d_model]
→ DiT
```

对于大小为 `p_h × p_w` 的 patch：

```text
N = (H/p_h) × (W/p_w)
每个 patch 展平前包含 C × p_h × p_w 个数
```

例子：

```text
latent：[4,32,32]
patch：4×4
token 数：8×8 = 64
每个 patch 的元素数：4×4×4 = 64
```

展平后的 patch 还要通过线性投影变成长度为 `d_model` 的 Transformer token。每个 token 表示 latent 中的一小块空间区域，而不是一个原始像素。

切 latent 的主要价值是：VAE 已经压缩原始像素，使空间尺寸和 token 数量显著减少；之后还可以 unpatchify 并通过 VAE decoder 还原图像。

## 3. 视频与 Spacetime Patch

```text
图片 latent：[C,H,W]
视频 latent：[C,T,H,W]
```

- `C`：latent 特征通道。
- `T`：latent 时间长度。
- `H、W`：latent 空间尺寸。

视频使用大小为 `p_t × p_h × p_w` 的 spacetime patch：

```text
N = (T/p_t) × (H/p_h) × (W/p_w)
每个 patch 的元素数 = C × p_t × p_h × p_w
```

例子：

```text
视频 latent：[4,16,64,64]
时空 patch：[2,4,4]
token 数：8×16×16 = 2048
每个 patch 的元素数：4×2×4×4 = 128
```

一个 spacetime token 表示某个局部空间区域在一小段连续时间内的信息，但不保证始终对应同一个物体，因为物体可能移动出该区域。

需要准确区分：patch 是沿 `T、H、W` 切分，`C` 是每个 patch 内包含的特征通道。

## 4. 3D VAE 为什么降低成本

```text
原始视频 [3,T₀,H₀,W₀]
→ 3D VAE Encoder
→ latent video [C,T,H,W]
→ spacetime patch tokens
→ diffusion / DiT
→ 3D VAE Decoder
→ 输出视频
```

2D VAE 通常逐帧处理并主要压缩空间；3D VAE 联合处理相邻帧，可以同时压缩时间和空间，并利用连续帧之间的大量冗余。

完整因果链：

```text
压缩 T、H、W
→ latent 元素减少
→ spacetime token 数量减少
→ Attention score 矩阵缩小
→ 计算量和显存需求下降
```

标准 self-attention 的主要成本随 token 数量近似按 `N²` 增长，因此减少 token 会带来显著收益。

压缩不能无限增强，因为 VAE 是有损压缩。过强压缩会丢失纹理、快速运动和短时细节，产生模糊、闪烁或重建错误，并限制最终视频质量。

3D VAE 压缩和 spacetime patchify 也不是一回事：前者学习压缩视频表示，后者把压缩后的 latent 分组成 Transformer tokens。

## 5. Self-Attention 与 Text Cross-Attention

设视频 tokens 为 `X∈R^(N×d)`，文本 embeddings 为 `Y∈R^(M×d)`。

### 5.1 视频 Self-Attention

```text
Q = XW_Q
K = XW_K
V = XW_V
```

Q、K、V 都来自视频 tokens，用于建模不同时间和空间位置之间的关系。

### 5.2 文本 Cross-Attention

```text
Q = XW_Q       ← 视频
K = YW_K       ← 文本
V = YW_V       ← 文本
```

视频 token 查询文本语义，使生成画面符合文本条件。若有 `N` 个视频 Query 和 `M` 个文本 Key：

```text
QKᵀ：[N,d] × [d,M] = [N,M]
Attention 输出：[N,M] × [M,d_v] = [N,d_v]
```

所以权重矩阵形状是 `[N,M]`，输出数量由 Query 数量决定，仍对应 `N` 个视频 token。

例子：6 个视频 token 查询 10 个文本 token，权重矩阵为 `[6,10]`，最终输出 6 个融合文本信息的视频表示。

## 6. Action Conditioning 的三种注入方式

### 6.1 全局条件向量

把 action embedding 与 timestep、文本或其他全局条件融合，再通过 AdaLN 等机制调节 DiT 各层。成本低，但细粒度时间对齐较弱。

### 6.2 Action Tokens

把动作序列编码为一个或多个 token，让视频 Query 通过 cross-attention 查询动作 K/V。它更灵活，也适合较长动作序列，但会增加 token 与计算量。

### 6.3 时间对齐的 Action Embeddings

为每帧或每个视频 chunk 配置对应动作表示：

```text
观察 o_t + 动作 a_t → 下一状态 o_(t+1)
```

这能帮助机器人模型学习哪个时间位置的动作导致了后续状态变化。这里强调的是与帧或 chunk 的时间位置对齐，不是单纯与“帧率数值”对齐；动作表示也不一定必须是独立 token。

## 7. VLA 与 Action-Conditioned WAM

```text
VLA policy：观察 + 语言指令 → 可执行动作

Action-conditioned WAM：
当前观察 + 给定动作 → 该动作造成的未来状态
```

两者可以组合：VLA 或 planner 提出候选动作，WAM 预测候选动作的后果，系统再选择更合适的动作。

## 8. 今日自测修正版

1. 图片 latent 为 `[C,H,W]`，视频 latent 多了时间维，写作 `[C,T,H,W]`。
2. Image patch 只覆盖空间区域；spacetime patch 同时覆盖局部时间与空间。`[4,16,64,64]` 使用 `[2,4,4]` patch 会产生 2048 个 token，每个 patch 有 128 个数。
3. 3D VAE 压缩 `T、H、W`，使 latent、token 和 Attention 矩阵缩小，进而降低计算与显存；不能无限压缩，因为它会丢失信息。
4. 视频 self-attention 的 Q/K/V 全来自视频；文本 cross-attention 的 Q 来自视频，K/V 来自文本。6 个视频 Query 与 10 个文本 Key 产生 `[6,10]` 权重矩阵和 6 个输出。
5. Action conditioning 可以作为全局条件、action tokens 或时间对齐的 action embeddings；根据观察输出动作属于 VLA，根据给定动作预测未来属于 action-conditioned WAM。

## 9. 今日 5 句话

1. 图片 latent 是 `[C,H,W]`，视频 latent 是 `[C,T,H,W]`，多出的 `T` 表示时间。
2. Image patch 覆盖二维空间，而 spacetime patch 覆盖一小段时间和一小块空间，并被投影成视频 token。
3. 3D VAE 通过联合压缩时间与空间减少 latent 和 token 数量，从而降低 Video DiT 的计算与显存成本。
4. 视频 self-attention 的 Q/K/V 都来自视频，文本 cross-attention 则由视频 Q 查询文本 K/V，输出数量由视频 Query 数量决定。
5. 动作可以作为全局条件、action tokens 或时间对齐 embeddings 注入，使视频 DiT进一步连接到 action-conditioned WAM。

## 10. 需要复习的薄弱点

### 10.1 Cross-Attention 的 K/V 来源

最终复测已经答对，但学习过程中曾将两种 Attention 合并。需要固定：

```text
Self-Attention：Q视频、K视频、V视频
Text Cross-Attention：Q视频、K文本、V文本
```

在当前标准结构中，不说一次文本 cross-attention 的 K/V 分别来自视频和文本。

### 10.2 输出数量由 Query 数量决定

```text
N 个 Query 查询 M 个 Key/Value
→ 权重矩阵 [N,M]
→ N 个输出
```

### 10.3 切 latent 的主要价值

不仅是“之后能够 decode 回像素”，更重要的是 VAE 已经压缩原始数据，使 DiT面对的空间尺寸和 token 数显著减少。

### 10.4 3D VAE 与 Patchify 的边界

```text
3D VAE：学习有损的时空压缩表示
Patchify：把 latent 分组并线性投影为 tokens
```

## 11. 过关判断

Day 10 基本过关。形状、token 数量、3D VAE 成本链和三种 action conditioning 已经掌握；经过纠正后也能稳定区分 self-attention 与 text cross-attention。后续应继续复习“输出数量由 Query 数量决定”和“3D VAE 不等于 patchify”。
