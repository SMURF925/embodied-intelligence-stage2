# Stage 2.5 Day 9：一次真实开源视频推理

> 主路线是 Diffusers CogVideoX。没有 CUDA 时先完成代码审计 L0；有合适显存后再完成真实推理 L1。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 9`，先看 dataclass 与 JSON 记录；这一天不要求凭记忆写第三方 pipeline API。

## 1. 两条路线

### 路线 A：Mac 代码审计

在官方 pipeline 文档和源码中定位：

```text
tokenizer / text_encoder：文本条件
vae.encode / vae.decode：像素与 video latent
transformer：预测去噪方向
scheduler：管理 timestep 与 latent 更新
export_to_video：输出帧与 mp4
```

必须记录准确文件/类/方法，不只写概念名。

### 路线 B：Windows/CUDA 真实推理

1. 先记录 `nvidia-smi`、显存和可用磁盘；
2. 按执行当天的官方 CogVideoX Diffusers 文档选模型；
3. 固定 seed、prompt、steps、height、width、frames；
4. 记录完整命令、包版本、runtime 和 peak VRAM；
5. 改变 prompt 中一个关键属性，检查输出是否响应。

模型较大，下载和安装命令不在今天预先写死。执行时只使用当时官方文档与选定 commit 的 README。

## 2. 证据报告

使用 `stage2_5/labs/day09_pipeline_audit.py` 生成 JSON 报告。

```text
mode=audit：允许没有真实 mp4，但五个组件定位必须齐全
mode=inference：还必须有输出路径、shape、finite、耗时和输入响应记录
```

运行 schema 测试：

```bash
pytest -q stage2_5/tests/test_day09_pipeline_audit.py
```

## 3. 必须回答

1. VAE 压缩了哪些维度？
2. Transformer/DiT 的输入和输出 shape 是什么？
3. scheduler 和 transformer 各自负责什么？
4. prompt 在什么位置变成 embedding？
5. 最终 latent 如何变成 mp4？

## 4. 资料

- CogVideoX Diffusers 官方文档：https://huggingface.co/docs/diffusers/api/pipelines/cogvideox
- Diffusers 视频生成：https://huggingface.co/docs/diffusers/using-diffusers/text-img2vid
- CogVideo 官方仓库：https://github.com/zai-org/CogVideo
- CogVideoX 论文：https://arxiv.org/abs/2408.06072

## 5. 停止条件

如果硬件不足、下载不可用或环境冲突超过预定时间：

```text
保存错误原文
-> 记录已排除的原因
-> 完成 audit 路线
-> 等 Windows/云 GPU 可用时补跑 L1
```

## 6. 验收

- L0 有五个组件的代码定位；
- L1 有可打开的 mp4、完整环境与性能证据；
- 至少完成 L0，硬件到位后必须补 L1；
- 填写 `stage2_5/review/Day09_实验记录.md`。
