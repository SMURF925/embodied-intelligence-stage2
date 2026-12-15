# Day 9 L1：CogVideoX-2B 真实推理

目标是用真实预训练权重生成并保存一段视频。此前的 `review/Day09_实验记录.md` 和 `artifacts/day09/pipeline_audit.json` 只完成了 L0 源码审计，不是推理结果。只有生成 MP4、帧数核验和资源记录都完成，才能将这项标为 L1。

**最新状态（2026-12-13）**：魔搭 A10 上的 L1 已完成。使用 50 步、种子 42 的详细夜景汽车提示词，生成并回读了 49 帧非空白视频；[可播放 MP4](../artifacts/day09/day09_cogvideox_contrast42_recovered.mp4)、[报告 JSON](../artifacts/day09/day09_cogvideox_contrast42_recovered.json) 已归档。详细参数与失败提示词的对照见[实验记录](../review/Day09_实验记录.md)。下文旧的“全白/未完成”内容保留为当时的排障历史，不代表当前状态。

## 模型、资源与停止条件

- 使用 `zai-org/CogVideoX-2b`，固定 revision `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`，fp16。官方给出的优化后 **显存起点约 4 GiB**，不是 RTX 3060 Laptop 6 GiB 的实测保证；权重文件和系统内存需求另算。
- 49 帧、720×480、8 fps 是该模型的固定视频配置。首次用 10 步做功能验收，画质可能差；确认跑通后再考虑 50 步。
- 原 WSL 记录：内存总量 6.7 GiB、可用约 6.2 GiB，模型仓库文件页约 13.8 GB；这明显增加权重加载时的内存不足风险。脚本默认要求运行时至少 **10 GiB 可用内存**，否则拒绝下载和运行。10 GiB 是谨慎的脚本门槛，不是官方保证值。
- 缓存默认放到 `/mnt/d/具身智能/hf-cache`（仓库外），先检查 D 盘至少 20 GiB 可用。输出 MP4 和记录放到仓库内 `stage2_5/artifacts/day09/`；MP4 已被 Git 忽略。
- 有任何下载、内存或 CUDA 错误，保留原始报错，停止在该步骤；不要把预检成功记作 L1。

## Ubuntu 终端操作

先进入仓库，预检不会下载权重：

```bash
cd '/mnt/d/具身智能/embodied-intelligence-stage1'
PY="$HOME/.venvs/embodied-stage25/bin/python"
"$PY" -m stage2_5.labs.day09_cogvideox_inference
```

若缺依赖，**只在这个虚拟环境**安装，然后重新预检：

```bash
"$PY" -m pip install 'diffusers==0.43.0' 'transformers>=4.44,<5' 'accelerate>=1.0' sentencepiece imageio-ffmpeg
"$PY" -m stage2_5.labs.day09_cogvideox_inference
```

若报告 `available RAM < 10 GiB`，先解决 WSL 内存；例如主机确实还有余量时在 Windows 用户目录的 `.wslconfig` 设置更大上限，关闭 WSL (`wsl --shutdown`) 后重新启动并用 `free -h` 检查。主机内存吃紧时改用内存更充足的云端实例。不要为通过检查盲目扩大 swap，也不要在 6.2 GiB 可用内存时强行下载并加载全套权重。`--allow-low-ram` 只是手动承担 OOM 风险的覆盖开关。

预检全部通过以后才运行（首次将下载大量权重）：

```bash
"$PY" -m stage2_5.labs.day09_cogvideox_inference --run
```

完成后检查 `stage2_5/artifacts/day09/cogvideox_2b.mp4` 和同名 `.json`。JSON 记录模型 revision、prompt、seed、10 步、49 帧、尺寸、运行时间及 PyTorch 峰值显存；它没有记录 `nvidia-smi` 的其他进程占用。测试结果须以实际输出为准。若需要更好的质量，确认资源余量后改用 `--steps 50 --output <新的MP4路径>`。

## 对照源码学习三个目标

1. **3D VAE encode/decode**：`AutoencoderKLCogVideoX.encode(video)` 把 `[B,3,49,480,720]` 的视频压缩为约 `[B,16,13,60,90]` 的 latent；`decode` 将 latent 还原为视频。纯文本生成从随机 latent 出发，所以本次实际只会经过 **decode**。要实测 encode，需另做视频输入或 VAE 往返实验，不能用生成的 MP4 冒充 encode 已执行。
2. **时空 patch embedding**：2B 配置 `patch_size=2`，没有 `patch_size_t`，即每个 latent 帧做 2×2 空间 patch，时间维已经被 VAE 压缩为 13 帧。视频 token 数为 `13 × (60/2) × (90/2) = 17550`；30 个头 × 64 维 = 1920 维特征。这里的时空 token 来自 VAE 时间压缩加逐帧空间 patch，不要误说它在 patch 层又按时间切了小块。
3. **文本条件注入**：T5 把 prompt 编码为最多约 `[B,226,4096]`；`CogVideoXPatchEmbed` 将它投影为 `[B,226,1920]` 并与视频 token 拼接。`CogVideoXBlock.attn1` 让两类 token 在联合注意力中交互。这实现了跨模态条件作用，但代码结构是 **joint attention**，不是一层独立的经典 cross-attention。

对应源码：

- [Diffusers CogVideoX pipeline](https://github.com/huggingface/diffusers/blob/2dfe4932476aca0837b7b09a36549232416282ed/src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py)：prompt 编码、采样、VAE decode。
- [CogVideoX VAE](https://github.com/huggingface/diffusers/blob/2dfe4932476aca0837b7b09a36549232416282ed/src/diffusers/models/autoencoders/autoencoder_kl_cogvideox.py)：`encode`、`decode`。
- [patch embedding](https://github.com/huggingface/diffusers/blob/2dfe4932476aca0837b7b09a36549232416282ed/src/diffusers/models/embeddings.py)：`CogVideoXPatchEmbed.forward`。
- [Transformer](https://github.com/huggingface/diffusers/blob/2dfe4932476aca0837b7b09a36549232416282ed/src/diffusers/models/transformers/cogvideox_transformer_3d.py)：`CogVideoXBlock.forward`。
- [注意力处理器](https://github.com/huggingface/diffusers/blob/2dfe4932476aca0837b7b09a36549232416282ed/src/diffusers/models/attention_processor.py)：`CogVideoXAttnProcessor2_0`。
- [固定模型配置](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/transformer/config.json)：头数、patch 大小与输入尺寸。

对照问题（先观察，不改代码）：为什么 49 帧进 VAE 后是 13 个 latent 时间步？这次推理中 `encode` 有没有被调用？文本 token 是在什么位置与视频 token 相遇的？

## 2026-12-10 实测资源与下一步

Ubuntu 预检：PyTorch `2.12.1+cu126`、RTX 3060 Laptop 6.0 GiB VRAM、D 盘剩余 180.5 GiB；WSL **可用 RAM 5.9 GiB**。缺少 `diffusers`、`transformers`、`accelerate`、`sentencepiece`。在 Ubuntu 调用 Windows PowerShell 查询宿主机，报告总物理 RAM **13.9 GiB**；D 盘剩余空间是硬盘容量，不能直接替代 RAM。把 WSL 上限提高到 10 GiB 也会挤压 Windows 的可用内存，不建议在本机强行加载完整 CogVideoX-2B。

已准备独立的 [`../notebooks/Day09_CogVideoX_Colab.ipynb`](../notebooks/Day09_CogVideoX_Colab.ipynb)：无需克隆私有仓库，在 Colab 上传笔记本后，先检查 GPU、系统 RAM 和磁盘，再决定是否安装依赖并下载公开模型。需要至少 20 GiB 系统 RAM、其中 18 GiB 当前可用，以及 14 GiB GPU VRAM（笔记本设定的保守门槛，不是官方最小值）。Colab 是否提供高内存实例及是否收费，取决于账号和当时的资源供应。

脚本和步骤已准备；执行环境不能启动用户的 WSL（`Wsl/E_ACCESSDENIED`），目前**没有下载模型或生成 MP4**。真实推理成功后再填写帧数、视频路径、耗时和显存峰值，并把失败时的首个报错完整保留。

## 2026-12-10 学习状态校正与魔搭入口

`../notebooks/Day09_CogVideoX_ModelScope.ipynb` 是另一位 AI 准备的魔搭 Notebook 草稿，尚未在云端运行。它提供了 3D VAE、视频 patch 和文本条件的解释与问题，**不代表学习者已经完成三个源码学习目标**。三个目标均待学习者亲自定位源码、解释数据流和 shape，并确认理解；其中纯文本生成不会调用 VAE encode，不能把源码讲解当成 encode 实测。`train_with_checkpoints` 仍按互动学习指导记忆暂停。

真实视频推理也尚未完成；必须以魔搭实例的实际资源、运行日志、可播放 MP4 和结果 JSON 为证据。魔搭模型 `ZhipuAI/CogVideoX-2b` 与 Hugging Face 审计 revision 属不同仓库，结果中应明确实际下载来源和版本；未固定版本时标为未固定，不得把 HF revision 充作魔搭权重版本。

## 2026-12-10 魔搭云端实测记录（推理走通，MP4 编码受阻）

### 资源实测（远超 notebook 门槛）
- 机型 DSW-GPU：NVIDIA A10，VRAM 22.1 GiB（标称 24）；系统 RAM 58.9 GiB（可用 56）；`/mnt/workspace` 为 NAS，剩余约 1036 TB。
- 镜像：`ubuntu22.04-cuda13.0.3-py312-torch2.13.0-1.40.1`。预装 torch `2.13.0+cu130`、diffusers `0.40.0`、modelscope `1.40.1`、transformers `5.16.1`、imageio `2.37.4`、系统 ffmpeg `4.4.2`。
- 剩余免费额度 35h49m。单次实例最长约 10h，空闲 1h 自动关闭；`/mnt/workspace` 数据实例释放后保留。

### 模型下载与来源
- `snapshot_download('ZhipuAI/CogVideoX-2b')` → 19 个文件，72 秒下完。本地路径 `/mnt/workspace/model-cache/models/ZhipuAI--CogVideoX-2b/snapshots/master`。
- 模型 revision 为 `master`（魔搭 API 确认），license apache-2.0，last_updated 2026-01-20。**HF revision `1137dacf...` 在魔搭仓库不存在**，仅作对照字段。

### 推理本体已走通
- `pipe(prompt=..., num_frames=49, num_inference_steps=10, guidance_scale=6.0, seed=42)` 完整跑完 10 步，约 48s，得到 49 帧、每帧 720×480。峰值显存 allocated 4.17 GiB / reserved 5.51 GiB。

### ⚠️ 当前卡点：VAE decode 输出全白
逐组件诊断结果（均已实测排除）：
- **T5 text_encoder 正常**：47.6 亿参数完整加载，`T5EncoderModel` 单独编码输出 `[1,17,4096]`，mean≈-0.00035。
- **transformer 去噪正常**：10 步跑完，去噪后 latent `[1,13,16,60,90]` fp16，min -1.88 / max 4.74 / mean 0.35（有真实分布）。
- **VAE 单独正常**：fp32 + `torch.randn(1,16,13,60,90)` 直接 decode 输出 `[1,3,49,480,720]`，min -23 / max 6.78（有内容）；后处理 `/scaling_factor(1.1526) → *0.5+0.5 → *255` 后 min 0 / max 255 / mean 121。
- **根因**：pipeline（diffusers 0.40）在 `decode_latents` 传给 VAE 的 latent 排列是 `[B, 13, 16, H, W]`（13 在前、16 在后），而 VAE 期望 `[B, 16, 13, H, W]`。维度顺序不匹配 + 通道数 13≠16，导致 decode 静默输出全白（min=max=mean=255）。
- 这是**模型格式（transformer config `_diffusers_version: 0.30.0.dev0`、VAE `0.32.0.dev0`）与镜像 diffusers 0.40 的版本错配**，非操作失误、非模型损坏。

### 已尝试但未成功的修复
1. VAE 单独换 fp32 + latent cast fp32 → `Input type (float) and bias type (c10::Half)` 类型不匹配。
2. `permute(0,2,1,3,4)` 纠正维度，但 `enable_tiling` 仍开 → tiled_decode 切 tile 报 `got 13 channels instead of 16`。
3. bf16 + 官方 `enable_model_cpu_offload` → 仍全白。

### 下一步两个方案（待学习者选择）
- **方案一（推荐）**：降级 diffusers 到与模型 config 标注一致的 `0.31.0`/`0.32.0`，pipeline 与模型格式天然匹配，无需 hack。一条 `pip install 'diffusers==0.31.0'` 后重跑原始 `day09_cogvideox_run.py`。
- **方案二**：继续 hack——`permute(0,2,1,3,4)` 纠正维度 + **关闭 `enable_tiling`**（只留 slicing）+ 保持 fp16，三个条件同时满足。之前失败是因为 tiling 与 permute 冲突，尚未验证「关 tiling + permute」组合。

### 当前状态判定
- **L0（源码审计）：已完成**（见 `review/Day09_实验记录.md` 与 `artifacts/day09/pipeline_audit.json`）。
- **L1（真实推理）：推理本体已跑通，但 MP4 因 VAE decode 全白未生成有效视频，故 L1 仍未完成**。不虚构已完成。
- 云端产物：`/mnt/workspace/day09_cogvideox_2b.mp4`（3468 字节，全白，无效）与同名 `.json`（记录真实推理参数与显存，但 output_bytes 为无效值）。未下载到 Mac。

## 2026-12-12 复核更正

上面的「维度顺序错配是根因」「推荐降级 diffusers 或额外手动 permute」是当时的排障假设，**不应当作为已证实结论执行**。核对 Diffusers 0.40.0 源码后，`decode_latents` 已将 `[B,F,C,H,W]` 转成 VAE 所需的 `[B,C,F,H,W]`。全白帧出现在编码 MP4 之前；先前用随机 latent 单测 FP32 VAE，也不能证明真实去噪 latent 的解码结果。

补做时先用 [`../notebooks/day09_cogvideox_recover.py`](../notebooks/day09_cogvideox_recover.py) 检查缓存，再保存一次去噪 latent，最后单独用 FP32 VAE 解码并核验像素变化、MP4 回读和 prompt 响应。详细命令与失败分支见 [`../artifacts/day09/云端推理_排障存档.md`](../artifacts/day09/云端推理_排障存档.md)。新的有效 MP4 尚未生成，L1 仍未完成。
