# Stage 2.5 Day 5：训练并采样 Tiny GPT

> 今天把 Day 1-4 的零件组成一个可训练语言模型。首要目标是证明数据流和 loss 正确，不是追求高质量文本。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 5`，先单独看 Embedding、ModuleList、cross entropy、采样和 `cat`，不要第一次见到这些 API 就直接组合整台 GPT。

## 1. 完整数据流

```text
text
-> Day 4 tokenizer
-> token IDs [B,N]
-> token embedding [B,N,D]
-> N 个 Transformer blocks
-> final norm
-> LM head [B,N,vocab_size]
-> cross entropy
```

每个 block：

```text
x = x + causal_attention(norm1(x))
x = x + mlp(norm2(x))
```

这是 pre-norm 结构。残差连接保留原输入，norm 在每个子层前控制数值尺度。

## 2. Next-token 训练对

原 token 序列：

```text
[10, 20, 30, 40, 50]
```

当 `seq_len=4` 时：

```text
input:  [10, 20, 30, 40]
target: [20, 30, 40, 50]
```

每个位置只根据自己及之前 token 预测目标。这就是 causal mask 不能出错的原因。

## 3. 作业

打开 `stage2_5/labs/day05_tiny_gpt.py`，完成：

```text
make_next_token_batch
CausalTransformerBlock.forward
TinyGPT.forward
TinyGPT.generate
```

采样时：

```text
temperature 越小 -> 分布越尖、输出越保守
top_k 越小 -> 只从最高概率的少数 token 中采样
```

限制：不调用现成 GPT 模型，不把 causal 测试删掉来换取 loss 下降。

## 4. 分步验收

```bash
pytest -q stage2_5/tests/test_day05_tiny_gpt.py -k batch
pytest -q stage2_5/tests/test_day05_tiny_gpt.py -k "shape or causal"
pytest -q stage2_5/tests/test_day05_tiny_gpt.py
python -m stage2_5.labs.day05_tiny_gpt
```

## 5. 必做训练实验

使用一段可公开保存的小文本，固定 seed，记录：

```text
模型参数量
vocab size / seq_len / batch size
第 1、10、50、100... 步 loss
checkpoint 路径
temperature = 0.5 / 0.8 / 1.2 的采样
top_k = None / 20 / 5 的采样
```

保存到 `stage2_5/artifacts/day05/`，不要将大 checkpoint 提交到 Git。

## 6. 失败检查

```text
loss 不降：检查 target 是否右移、learning rate、梯度是否为 None
loss 突然 NaN：检查输入 ID 范围、logits、梯度范数
采样超出词表：检查 softmax 维度和 multinomial 输入
训练文本被原样复制：小语料过拟合，不等于通用语言能力
```

## 7. 资料

- CS336 Assignment 1：https://github.com/stanford-cs336/assignment1-basics
- CS336 课程：https://cs336.stanford.edu/
- PyTorch CrossEntropyLoss：https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html

## 8. 验收

- Day 5 测试全部通过；
- loss 有明显下降并保存曲线；
- checkpoint 可重新加载；
- 至少三组采样并说明差异；
- 填写 `stage2_5/review/Day05_实验记录.md`。
