# Stage 2.5 Day 5 实验记录

## 带练记录（先填）

- 今天新用的 API：`nn.Embedding`、`nn.ModuleList`、`nn.LayerNorm`、`nn.Sequential`、`F.cross_entropy`、`F.softmax`、`torch.topk`、`masked_fill`、`torch.multinomial`、`torch.save/load`
- 最高求助等级：`H3`（训练、checkpoint 与曲线记录脚本由 AI 补全）
- 我做的单变量修改：训练配置固定，对比三组 temperature/top-k 采样设置
- 修改前的预测：低 temperature/小 top-k 更保守，高 temperature 更多样
- 实际结果：三组均几乎逐字复现训练文本，表明小语料过拟合使分布过尖
- 明天要脱离完整答案重写的函数：`TinyGPT.generate`


> 完成日期：2026-11-23

## 1. 配置

```text
corpus：Hamlet Act 3 Scene 1 公版片段，重复 24 次
vocab size：336
parameters：72,768
d_model / heads / layers：48 / 4 / 2
seq_len / batch_size：32 / 16
optimizer / learning rate：AdamW / 0.003
device：CPU
seed：31
```

## 2. Shape Trace

```text
token IDs：`[B,N]`
embedding：`[B,N,48]`
attention weights：`[B,4,N,N]`
block output：`[B,N,48]`
logits：`[B,N,336]`
```

## 3. 测试与训练

```text
pytest：`5 passed in 1.09s`
loss checkpoints：`45.5445 -> 10.5953 -> 0.0761 -> 0.0146 -> 0.0080` (step 0/10/50/100/200)
checkpoint path：`stage2_5/artifacts/day05/tiny_gpt.pt`
reload result：同一 prompt 上 logits 最大误差 `0.0`
```

## 4. 采样

| temperature | top_k | output | 观察 |
|---:|---:|---|---|
| 0.5 | 5 | `To be, or not to be...` | 几乎逐字复现训练文本 |
| 0.8 | 20 | `To be, or not to be...` | 与低温设置一致 |
| 1.2 | None | `To be, or not to be...` | 仍一致，说明预测分布已非常尖 |

## 5. 结论

loss 下降能支持：

模型能在当前配置上优化，并学会这份重复小语料的 next-token 规律。

采样结果能支持：

模型对训练内 prompt 的预测很有信心；在本实验中，改变 temperature/top-k 没有造成可见差异。

本实验不能支持：

不能证明通用语言理解、未见文本泛化或大规模训练稳定性。三组同时改变 temperature 和 top-k，也不能分离归因各自效果。

失败样例：

prompt `To be` 编码时结尾 BPE 边界与训练中的 `To be,` 不同，生成为 `To bet to be...`，显示小数据过拟合对 prompt tokenization 边界很敏感。
