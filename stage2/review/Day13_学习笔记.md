# Day 13：读通 CogVideoX 视频生成推理 Pipeline

> 完成日期：2026-09-24  
> 主题：模型加载、Prompt 编码、CFG、Latent 去噪、Scheduler、VAE Decode 与 Action Conditioning

## 1. 今日路径选择

本机检查结果：

```text
架构：Apple Silicon arm64
NVIDIA CUDA GPU：无
本地 CogVideoX / Open-Sora 仓库与 checkpoint：无
```

因此选择课程路径 B：读通官方推理 pipeline，不下载和运行大型权重。学习对象为 CogVideoX 官方 Diffusers CLI 及 Hugging Face Diffusers 中的 CogVideoX Pipeline 实现。

参考：[CogVideoX 官方 CLI](https://github.com/zai-org/CogVideo/blob/main/inference/cli_demo.py)、[CogVideoX Diffusers Pipeline](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py)。

## 2. Pipeline 的五个核心组件

```text
CogVideoXPipeline
├── tokenizer
├── text_encoder
├── transformer
├── scheduler
└── VAE
```

| 模块 | 输入 | 输出或职责 |
|---|---|---|
| Tokenizer | prompt 字符串 | token IDs |
| Text Encoder | token IDs | prompt embeddings |
| Video Transformer / DiT | 带噪 latent、diffusion timestep、文本条件 | 预测噪声、velocity 或其他去噪目标 |
| Scheduler | 当前 latent、timestep、模型预测 | 按采样公式计算下一步 latent |
| VAE | latent | 在最终阶段解码成像素视频 |

## 3. `from_pretrained()` 做了什么

```python
pipe = CogVideoXPipeline.from_pretrained(model_path, torch_dtype=dtype)
```

这不只是导入 Python 包，而是：

```text
读取本地目录或模型仓库配置
→ 找到每个组件的类、子目录和权重
→ 实例化 tokenizer、text encoder、transformer、VAE、scheduler
→ 加载配置和训练权重
→ 组装为可调用的 Pipeline
```

Tokenizer 与 scheduler 主要依赖规则或配置；text encoder、transformer 和 VAE 包含训练得到的参数。

## 4. 完整文本生成视频流程

```text
1. 加载 tokenizer / text encoder / transformer / scheduler / VAE
2. prompt → tokenizer → token IDs
3. token IDs → Text Encoder → prompt embeddings
4. Scheduler 准备 diffusion timesteps
5. 按视频 latent shape 初始化随机噪声 x_T
6. 对每个 timestep：
   a. Transformer 根据 x_t、t、prompt embeddings 预测噪声/velocity
   b. CFG 合并有条件与无条件预测
   c. Scheduler 按采样公式更新 x_t → x_(t-1)
7. 循环结束得到最终视频 latent
8. VAE decode → 像素帧
9. 后处理并按照 fps 导出 MP4
```

## 5. Prompt 到条件表示

```text
prompt 字符串
→ T5 Tokenizer
→ token IDs
→ T5 Text Encoder
→ prompt embeddings
→ 作为 encoder_hidden_states 传入 Video Transformer
```

Text Encoder 的输出本身就是 embeddings，不需要再经过一个名为“text embedding”的额外步骤。

CogVideoX Pipeline 会对文本执行 padding、truncation 和 special token 处理，然后调用 T5 Encoder：

```python
text_inputs = tokenizer(prompt, ...)
text_input_ids = text_inputs.input_ids
prompt_embeds = text_encoder(text_input_ids)[0]
```

## 6. Classifier-Free Guidance

CFG 同时计算：

```text
无条件或负向条件 → noise_uncond
正向 prompt 条件 → noise_text
```

组合公式：

```text
noise_cfg
= noise_uncond
+ guidance_scale × (noise_text - noise_uncond)
```

`noise_text - noise_uncond` 表示加入文本条件后预测发生的变化方向。放大这个差值可以增强 prompt 对生成结果的影响。

实现时常把 latent 复制到 batch 维，并将 negative/unconditional embeddings 与 positive embeddings 拼接，一次 Transformer forward 得到两份预测；这不是最终生成两段独立视频。

Negative prompt 只是软引导，不是硬约束。它不能保证指定内容绝对不出现，也不能替代模型能力、训练数据或物理约束。Guidance scale 过大还可能带来失真或不稳定。

## 7. Latent 去噪循环

文本生成视频没有待编码的原始视频，因此直接初始化随机 latent：

```text
x_T ~ N(0,I)
```

随机 seed 控制初始噪声，有助于在同一模型、参数和环境下复现实验。

核心伪代码：

```python
latents = random_noise()
scheduler.set_timesteps(num_inference_steps)

for t in scheduler.timesteps:
    model_input = scheduler.scale_model_input(latents, t)
    prediction = transformer(
        hidden_states=model_input,
        encoder_hidden_states=prompt_embeds,
        timestep=t,
    )
    prediction = apply_cfg(prediction)
    latents = scheduler.step(prediction, t, latents).prev_sample
```

## 8. Transformer 与 Scheduler 的职责

```text
Transformer 输入：
x_t + diffusion timestep t + prompt embeddings

Transformer 输出：
预测噪声 / velocity / 其他去噪目标
```

```text
Scheduler 输入：
x_t + timestep t + Transformer 预测

Scheduler 输出：
更新后的 latent x_(t-1)
```

不能说 Scheduler “预测噪声”或“预测下一步方向”。预测由 Transformer 完成；Scheduler 根据算法和公式执行实际更新。

## 9. VAE Decode 与三个时间参数

VAE decode 通常只在去噪循环结束后发生：

```text
最终 latent x_0
→ scaling factor 处理
→ VAE decode
→ 像素帧
→ 导出 MP4
```

每步都 decode 会增加大量计算和显存，而且 scheduler 只需在 latent 空间更新，无需查看像素视频。

三个参数不属于同一种“步数”：

- `num_inference_steps`：扩散去噪迭代次数。
- `num_frames`：生成视频包含多少帧。
- `fps`：导出播放时每秒显示多少帧。

## 10. Action Conditioning 的四个候选层次

### 10.1 写入 Prompt

几乎不改代码，但只有语言语义，无法精确对应关节、末端位姿、夹爪或速度等控制量，因此不算可靠的机器人 action conditioning。

### 10.2 全局 Action Condition

```text
action → Action Encoder → global vector
→ 与 timestep/text condition 融合
→ AdaLN 调节 Transformer
```

这是较容易实现的真正结构改造，但时间粒度较粗。

### 10.3 Action Tokens

将动作序列编码为 tokens，与 text context 拼接或作为额外 K/V 供视频 Query 查询。需要处理 attention mask、位置编码、模态区分和 forward 接口。

### 10.4 时间对齐的 Action Embeddings

把每个动作加入对应帧或 latent chunk，直接支持：

```text
(o_t,a_t) → o_(t+1)
```

它最适合学习哪个动作造成了哪个后果。

仅修改推理脚本并传入 action tensor 不够。模型训练时没有见过这种输入，可能忽略它或产生异常表示；还需要 Action Encoder、模型接口、时间与动作空间正确对齐的数据，以及带动作条件的训练或微调。

## 11. 今日自测修正版

1. Pipeline 先加载五个组件，编码 prompt，准备 timesteps 和随机 latent，再由 Transformer 预测、CFG 合并、scheduler 多步更新，最后 VAE decode 并导出 MP4。
2. Transformer 输入 `x_t、t、text embeddings` 并输出去噪预测；scheduler 输入该预测和当前状态，按公式输出 `x_(t-1)`，自身不负责理解内容或预测噪声。
3. Prompt 经 tokenizer 变成 IDs，再经 text encoder 得到 embeddings；CFG 放大正向预测相对无条件预测的差值。
4. VAE decode 在所有去噪步骤结束后执行；推理步数、视频帧数和播放 fps 是三个不同概念。
5. Action 可写进 prompt、作为全局条件、action tokens 或时间对齐 embeddings；最后一种最适合动作后果建模，但需要相应训练数据和模型训练。

## 12. 今日 5 句话

1. CogVideoX Pipeline 将 tokenizer、text encoder、video transformer、scheduler 和 VAE 组合成完整视频生成系统。
2. Text Encoder 直接把 token IDs 转成 prompt embeddings，作为条件传给 Video Transformer。
3. Transformer 预测去噪目标，Scheduler 根据采样公式把当前 latent 更新成下一步 latent，两者职责不同。
4. CFG 放大正向文本预测相对无条件预测的变化方向，而 VAE 只在全部去噪结束后把 latent 解码成视频。
5. 真正的机器人 action conditioning 不只是把动作写进 prompt，还需要可对齐的动作表示、模型接口和带动作数据的训练。

## 13. 历史薄弱点复习结果

### 13.1 Causal Mask：本轮通过

已能完整复述：

```text
未来 score = -inf
→ exp(-inf)=0
→ 不贡献 softmax 分母
→ 未来权重严格为 0
→ 合法位置重新归一化且总和为 1
```

### 13.2 Underflow / Overflow：本轮通过

```text
Underflow：数值绝对值太小，低精度无法有效表示，被舍入为 0。
Overflow：数值绝对值太大，超过表示上限，变成 inf 并可能产生 NaN。
```

Loss scaling 主要防 underflow；scale 太大反而可能导致 overflow。

### 13.3 VAE 与 Patch 接口：本轮通过

```text
VAE encode：像素视频 → 压缩 latent
Patch embedding：latent → Transformer tokens
Unpatchify：patch 输出/tokens → latent 网格
VAE decode：latent → 像素视频
```

## 14. 需要复习的薄弱点

### 14.1 `from_pretrained()` 不等于 import

它会根据配置实例化和加载各个组件，并组装 Pipeline；Python `import` 只让代码符号可用。

### 14.2 Scheduler 不执行模型预测

```text
Transformer 预测；Scheduler 计算更新。
```

### 14.3 Text Encoder 的输出就是 Embeddings

不要说“text encoder 输出向量后再经过 text embedding”。正确链路是：token IDs 经 Text Encoder 直接得到 prompt embeddings。

### 14.4 完整 Pipeline 要包含初始化、循环和导出

复述时不要只讲 prompt 和单步去噪；还需包含模型加载、随机 latent、scheduler timesteps、多步循环、VAE decode 和 MP4 导出。

## 15. 过关判断

Day 13 基本过关。已经读通 CogVideoX Diffusers 推理主线，并能稳定区分 Transformer、Scheduler 和 VAE；Action Conditioning 的四个候选层次也已掌握。历史复习三题全部准确，应降低抽查频率，但以后仍做间隔回访。
