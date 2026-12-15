# Stage 2.5 Day 9 实验记录

## Windows 6 GiB 候选筛选（2026-12-03；尚未下载或推理）

首选：`zai-org/CogVideoX-2b`（官方示例也使用旧 ID `THUDM/CogVideoX-2b`），审阅 revision `1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01`，Diffusers 文本生成视频、FP16。官方模型卡称 Diffusers FP16 配合全部省显存优化时显存从约 4 GB 起，但只在 A100/H100 上测量；RTX 3060 Laptop 6 GiB 是否足够必须实测，不能写成已达到 L1。官方仓库文件页标示 13.8 GB，下载前应检查实际所需文件大小与 D 盘缓存空间。官方示例为 49 帧、720×480、8 fps、50 去噪步；先沿用原生分辨率，避免为了省显存随意改成模型不支持的分辨率。

其他候选：CogVideoX-5b 的模型卡虽给出优化后约 5 GB 起点，但 5B 权重与 CPU 卸载负担更大，6 GiB 显卡加 16 GiB 宿主内存的余量太少，暂不选；Diffusers 的 LTX-Video 优化示例约需 10 GB VRAM，暂不选。以上门槛都是官方示例条件下的数字，并非本机实测。

| 核对项 | 当前结果 |
|---|---|
| 显存 | 本机 6 GiB；官方优化后的 FP16 起点约 4 GB，实际峰值未知 |
| 磁盘 | 2026-12-03 Windows .NET 查询 D 盘可用约 180.9 GiB、C 盘约 6.3 GiB；模型缓存应放 D 盘 |
| 系统内存 | 用户在 WSL 实测 `free -h`：总 6.7 GiB、available 6.2 GiB、swap 2.0 GiB；宿主 16 GiB。CPU 顺序卸载可能受限 |
| 输出目标 | 49 帧 / 720×480 / 8 fps，生成 MP4；仅是规划，暂无输出 |
| 条件 | `enable_sequential_cpu_offload()`、`vae.enable_slicing()`、`vae.enable_tiling()`；性能可能很慢 |
| 停止条件 | 依赖冲突、内存不足、下载不可用时记录错误，不把审计或部分权重加载记作 L1 |

用户在 WSL 实测 `df -h ~ /mnt/d`：Ubuntu 根目录显示 944 GiB available，D 盘实际挂载显示 181 GiB available。根目录是动态增长的 WSL 虚拟磁盘，不应把 944 GiB 误读成宿主物理盘剩余；下载前将 Hugging Face 缓存明确设在 D 盘，并以 D 盘剩余量为准。当前 6.7 GiB WSL 内存与 2 GiB swap 对 13.8 GB 模型的 CPU 顺序卸载可能形成瓶颈；不保证能够本地完成 L1。

来源：[模型卡](https://huggingface.co/zai-org/CogVideoX-2b)、[文件页](https://huggingface.co/zai-org/CogVideoX-2b/tree/main)、[Diffusers CogVideoX 文档](https://huggingface.co/docs/diffusers/api/pipelines/cogvideox)。本段只做资源筛选；下方组件定位、JSON 报告和推理证据仍待完成。

## 带练记录（先填）

- 今天新用的 API：`PipelineAudit` 的 L0 JSON 报告；第三方 pipeline API 只读源码审计，没有运行。
- 最高求助等级：本次为源码审计，未进行新的手写 TODO 带练。
- 我做的单变量修改：将原有审计报告从 Mac 环境记录更新为本机 Windows/WSL 条件，并固定模型 revision。
- 修改前的预测：模型权重未运行时报告必须保持 audit，推理证据字段为空。
- 实际结果：报告 `validate() == []`，五个组件定位齐全；未产生视频。
- 明天要脱离完整答案重写的函数：无；下一步是 L1 环境与模型加载准备。


> 完成日期：2026-12-03
> 完成级别：L0 audit；L1 inference 未完成

## 环境与版本

```text
repository / commit：https://github.com/huggingface/diffusers / 2dfe4932476aca0837b7b09a36549232416282ed
model ID / revision：zai-org/CogVideoX-2b / 1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01
device / VRAM：Windows 10 + WSL2 Ubuntu 24.04；RTX 3060 Laptop 6 GiB；本次仅源码审计
package versions：Python 3.12.3、torch 2.12.1+cu126（用户 WSL 验证）；Diffusers 版本未运行核对
seed / prompt / steps：报告规划 seed=42、红色立方体向右移动；未执行生成，steps 未设置
full command：python -m stage2_5.labs.day09_audit_report（Windows 宿主 Python，仅生成审计报告）
```

## 组件定位

| 组件 | 文件/类/方法 | 输入 | 输出 |
|---|---|---|---|
| text condition | `src/diffusers/pipelines/cogvideo/pipeline_cogvideox.py`：`CogVideoXPipeline._get_t5_prompt_embeds / encode_prompt` | prompt 文本经 T5Tokenizer 转 token IDs | T5EncoderModel 生成 `[B,S,D]`；2B 配置 S≤226、D=4096 |
| VAE encode/decode | `src/diffusers/models/autoencoders/autoencoder_kl_cogvideox.py`：`AutoencoderKLCogVideoX.encode/decode`；pipeline `decode_latents` | 视频 `[B,3,49,480,720]` 或 latent `[B,16,13,60,90]` | 空间各压缩 8 倍、时间压缩比 4；本 T2V 路径直接创建噪声 latent，末端调用 decode |
| Transformer/DiT | `src/diffusers/models/transformers/cogvideox_transformer_3d.py`：`CogVideoXTransformer3DModel.forward` | `[B,F,C,H,W]` latent、文本 `[B,S,D]`、timestep | 同形状的噪声预测；CFG 时输入 batch 暂时变成 2B |
| Scheduler | `src/diffusers/schedulers/scheduling_ddim_cogvideox.py`：`CogVideoXDDIMScheduler.set_timesteps/step` | 预测噪声、当前 timestep、`x_t` | 上一步 latent `x_(t-1)`，维度不变 |
| Export | `src/diffusers/utils/export_utils.py`：`export_to_video` | VAE 解码后经 `video_processor.postprocess_video` 得到帧列表、fps | MP4 文件路径 |

源码链接和输入输出摘要也保存在下方 JSON 中；模型组件与默认 scheduler 由固定 revision 的 [model_index.json](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/model_index.json) 核对，VAE/Transformer 维度由同 revision 的 [VAE 配置](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/vae/config.json) 与 [Transformer 配置](https://huggingface.co/zai-org/CogVideoX-2b/blob/1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01/transformer/config.json) 核对。

## 运行证据

```text
output path / shape：未运行模型，无 mp4 和实际输出 shape
finite / range：未测量
runtime：未测量
peak VRAM：未测量
changed-input response：未测量
report JSON：stage2_5/artifacts/day09/pipeline_audit.json，mode=audit，validation errors=[]
```

## 结论与失败

能支持：五个组件的源码定位，以及计划中 49 帧 720×480 对应的 latent 形状 `[1,13,16,60,90]`（推导值，非实测）。VAE 压缩时间和空间；文本先经 tokenizer/T5 encoder 变成 embedding；Transformer 预测噪声，scheduler 用预测更新 latent；VAE 解码和 postprocess 得到帧，`export_to_video` 写出 MP4。

不能支持：任何实际模型输出、视频质量、显存峰值、耗时或 prompt 响应；这些须通过 L1 实测。

错误原文与排查：无模型运行错误；本机 Windows Python 能生成 L0 报告。WSL pytest 在当前受限进程中无法调用，需由 Ubuntu 终端运行。

## 2026-12-12 补做 3-2：复盘与验收

原指导文件的 3-2 要求：跑通一个开源视频推理，并能解释 3D VAE、时空 patch embedding、文本条件注入。选定的 CogVideoX-2B 不需要改成另一套模型。上文是 2026-12-03 的 L0 记录；2026-12-10 已在魔搭 A10 上完成 10 步去噪，但最后帧全白，旧 MP4 无效。因此现在的状态是 **L0 完成，L1 未完成**。

推理流程要按输入输出理解：prompt → tokenizer/T5 文本 embedding；随机 latent `[1,13,16,60,90]` → DiT 去噪预测 + scheduler 更新；最终 latent → VAE decode → 49 张 720×480 像素帧 → MP4。纯文本生视频没有执行 VAE encode；encode 是把已有像素视频压到 latent 的反方向。2B 的 patch embedding 对每个 latent 帧切 2×2 空间小块，得到 `13×30×45=17550` 个视频 token；文本 token 投影后与视频 token 拼接，在联合注意力里交互。原指导文件说的文本 cross-attention，在此实现里应精确说成 **joint attention 条件注入**。

旧排障存档把“pipeline 少做一次维度转换”写成根因，还推荐额外 `permute` 或降级；核对 Diffusers 0.40 源码后，这不是已证实结论。见 [`../artifacts/day09/云端推理_排障存档.md`](../artifacts/day09/云端推理_排障存档.md) 的更正。全白出现在 MP4 编码前，单纯重新编码无效。

补做入口：[`../notebooks/day09_cogvideox_recover.py`](../notebooks/day09_cogvideox_recover.py)。先 `check` 确认魔搭缓存和环境；再 `generate` 保存去噪后 latent；最后 `decode` 用 FP32 VAE 单独解码，并验证像素变化和 MP4 回读。如果云端缓存丢失，先确认实际模型路径再决定是否重新下载。成功后固定 seed/步数，只把红色立方体提示词改成蓝色立方体，再做一次对照；10 步画质差可以接受，但至少视频非空白且可播放，提示词响应仍需看实际画面，不能只凭文件存在断言成功。

待填写的实测证据：模型缓存路径与版本、生成 latent 的有限值/形状、FP32 VAE 输出统计、首/中/末帧预览、可播放 MP4 的 49 帧回读、耗时/显存、改提示词后的可观察差别。当前尚未在云端运行恢复脚本，不把准备工作记为 L1 完成。

## 2026-12-13 魔搭 A10 实测：L1 已完成

这一节更新上方的待办状态；保留旧记录供复盘。魔搭实例里使用 `/usr/local/bin/python`，实测 `torch 2.13.0+cu130` 且 `torch.cuda.is_available() == True`；先前另一次实例中 `python3` 是 CPU 版，不能据此判断当前 GPU 实例。模型来自魔搭缓存 `ZhipuAI/CogVideoX-2b` 的 `master`，未固定 revision；Diffusers 为 `0.40.0`，Transformers 为 `5.16.1`。

49 帧的 FP32 VAE 一次性解码在 A10 23 GiB 上 OOM；在 [`../notebooks/day09_cogvideox_recover.py`](../notebooks/day09_cogvideox_recover.py) 加 `vae.enable_tiling()` 后解码可完成。VAE 自检能重建左右两种颜色，因此“VAE 完全损坏”与“缺少额外维度转置”都不是这次全白的证据。最初的简短提示词 `A red cube moves slowly from left to right on a white table.` 在种子 42 下，无论 10 步还是 50 步，解码后仍几乎全白；不能把这两个输出当有效视频。

成功的受控对照保持 **模型、50 步、种子 42** 不变，只更换提示词：

```bash
/usr/local/bin/python /mnt/workspace/day09_cogvideox_recover.py generate --steps 50 --seed 42 --tag contrast42 --prompt 'A bright red sports car drives from left to right on a dark wet asphalt road at night. Blue neon lights reflect in puddles. The camera is stationary. The scene has vibrant red and blue colors.'
/usr/local/bin/python /mnt/workspace/day09_cogvideox_recover.py decode --tag contrast42
```

产物在魔搭实例的 `/mnt/workspace/day09_cogvideox_contrast42_recovered.mp4`，同目录有 `_recovered.json`、`_diagnostics.json`、`_preview.png` 和 `_latents.pt`。MP4、报告与首帧也已保存到本地：[视频](../artifacts/day09/day09_cogvideox_contrast42_recovered.mp4)、[报告](../artifacts/day09/day09_cogvideox_contrast42_recovered.json)、[首帧](../artifacts/day09/day09_cogvideox_contrast42_preview.png)。latent 为有限值，形状 `[1,13,16,60,90]`；MP4 回读得到 **49 帧、720×480、8 fps**，文件 926,403 字节，生成耗时 251.63 秒、解码耗时 23.83 秒。报告里的 PyTorch GPU 已分配峰值为 1.816 GiB，不等于进程或整卡的总显存占用。首/中/末帧像素标准差分别为 **42.793、41.768、43.937**，并在云端播放器目视确认：红色汽车从画面左侧移动到中间，画面不是静止或全白。另一次种子 7 的相同提示词也得到有效视频，`contrast50` MP4 为 956,298 字节，首/中帧平均绝对像素差约 10.56。

结论：3-2 的**真实视频推理 L1 已完成**，但这是一个有明显质量局限的基线，不等于高质量生成或机器人动作生成。提示词对照说明输出会随输入变化；两个提示词语义差别很大，因此不能据此评价细粒度属性控制能力。MP4、JSON 和首帧已归档并提交到本仓库。云端 latent 与更详细的诊断 JSON 保存在魔搭 `/mnt/workspace`。
