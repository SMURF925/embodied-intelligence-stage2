# Assignment 1: Attention、Causal Mask 与 KV Cache 代码笔记

> 记录日期：2026-12-10。行号按当前源码；以后改动源码时需重新核对。
> 两套实现不要混淆：Assignment 1 的小 GPT 使用带 RoPE 的完整序列 Attention；KV cache 在 Stage 2.5 Day 3 的独立实验中实现，尚未接入小 GPT 的生成路径。

## 1. 代码调用路线

训练和当前贪心生成走同一条模型前向路线：

```text
TrainableGPT.forward
  -> run_transformer_lm
  -> run_transformer_block
  -> run_multihead_self_attention_with_rope
  -> run_scaled_dot_product_attention
```

- 模型入口：`assignment1_basics/cs336_basics/trainable_gpt.py:74-84`。
- Transformer LM 逐层调用 block：`assignment1_basics/tests/adapters.py:543-550`。
- Block 调用带 RoPE 的多头 Attention：`assignment1_basics/tests/adapters.py:428-434`。
- 多头 Attention 投影、分头、旋转、建 mask、合头：`assignment1_basics/tests/adapters.py:271-299`。
- 缩放点积、应用 mask、softmax、聚合 V：`assignment1_basics/tests/adapters.py:151-157`。

## 2. 我写的 Attention 核心代码

下面是 [`run_scaled_dot_product_attention`](../assignment1_basics/tests/adapters.py#L123) 的实际计算部分（源码第 151-157 行）：

```python
q_kt = Q@K.transpose(-1,-2)
q_kt = q_kt/Q.shape[-1] ** 0.5
scores = q_kt
if mask is not None:
    scores = scores.masked_fill(~mask, float("-inf"))
softmaxed = torch.softmax(scores, dim=-1)
return softmaxed@V
```

本次训练时，`B=8、H=4、N=64、D_h=16`。按形状逐行看：

```text
Q、K、V                    [B,H,N,D_h]
K.transpose(-1,-2)       [B,H,D_h,N]
Q @ K^T                  [B,H,N,N]       每个 Query 对每个 Key 的分数
除以 sqrt(D_h)            [B,H,N,N]       缩放，不改变形状
softmax(dim=-1)           [B,H,N,N]       沿 Key 轴变成权重
weights @ V              [B,H,N,D_h]     每个 Query 汇总 Value
```

带 RoPE 的多头版本在 [`run_multihead_self_attention_with_rope`](../assignment1_basics/tests/adapters.py#L220)。以下是其关键语句，保持源码执行顺序：

```python
head_dim = d_model // num_heads
Q = (in_features@q_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
K = (in_features@k_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
V = (in_features@v_proj_weight.transpose(-1,-2)).reshape(*leading, seq_len, num_heads, head_dim)
Q = Q.transpose(-2,-3)
K = K.transpose(-2,-3)
V = V.transpose(-2,-3)

# 源码第 282-287 行先建立 token_positions/positions。
Q = run_rope(head_dim, theta, max_seq_len, Q, positions)
K = run_rope(head_dim, theta, max_seq_len, K, positions)
mask = torch.tril(
    torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device)
)
head_outputs = run_scaled_dot_product_attention(Q, K, V, mask)
merged_heads = head_outputs.transpose(-3, -2).reshape(*leading, seq_len, d_model)
return merged_heads @ o_proj_weight.transpose(-1, -2)
```

`in_features` 原来是 `[B,N,d_model]`；投影和分头后成为 `[B,H,N,D_h]`。RoPE 只作用于 Q/K，不作用于 V。各头输出合并回 `[B,N,d_model]`，再做输出投影。无 RoPE 的版本另见 `adapters.py:201-218`；训练中的 GPT 使用上面这个带 RoPE 的版本。

## 3. Causal Mask 究竟在哪几行

| 位置 | 作用 |
|---|---|
| [`adapters.py:293-295`](../assignment1_basics/tests/adapters.py#L293) | 为训练时带 RoPE 的多头 Attention 创建 `[N,N]` 下三角布尔 mask。 |
| [`adapters.py:297`](../assignment1_basics/tests/adapters.py#L297) | 把 mask 传给缩放点积 Attention。 |
| [`adapters.py:154-156`](../assignment1_basics/tests/adapters.py#L154) | 在 softmax **之前**将不允许的位置置为 `-inf`；softmax 后这些位置的权重为 0。 |
| [`day03_rope_kv_cache.py:143-167`](../labs/day03_rope_kv_cache.py#L143) | Day 3 增量推理使用绝对位置建立 `[N_new,N_total]` mask。 |

训练时 `True` 表示允许读取。`N=4` 时，四行分别允许读取 `0`、`0..1`、`0..2`、`0..3`，因此形成下三角。`[N,N]` 会广播到每个 batch、每个 head 的分数矩阵 `[B,H,N,N]`。

不能在 softmax 后才把未来位置清零：那样剩余合法权重不再自动加总为 1。先置 `-inf`，未来项在 softmax 分母中的贡献才是 0。

## 4. KV Cache 究竟在哪几行

Day 3 独立实现的关键位置：

| 位置 | 作用 |
|---|---|
| [`day03_rope_kv_cache.py:96-105`](../labs/day03_rope_kv_cache.py#L96) | `KVCache` 保存历史 `key/value`；`seq_len` 从 K 的倒数第二轴读取。 |
| [`day03_rope_kv_cache.py:121-140`](../labs/day03_rope_kv_cache.py#L121) | 第一次创建 cache；之后在 token 轴 `dim=-2` 追加新 K/V。关键 `torch.cat` 在第 127、132 行。 |
| [`day03_rope_kv_cache.py:203-222`](../labs/day03_rope_kv_cache.py#L203) | 读取历史长度，用绝对位置对本次新 Q/K 应用 RoPE。 |
| [`day03_rope_kv_cache.py:225-229`](../labs/day03_rope_kv_cache.py#L225) | 把本次新 K/V 加入 cache，建立 cached mask，用新 Q 查询全部历史 K/V。 |

追加和读取的核心代码（摘录；源码中的长调用在此压缩排版）：

```python
combined_key = torch.cat([cache.key, new_key], dim=-2)
combined_value = torch.cat([cache.value, new_value], dim=-2)

cache = append_kv_cache(cache, rotated_key, value)
mask = make_cached_causal_mask(x.shape[1], past_seq, device=x.device)
output, weight = scaled_dot_product_attention(
    rotated_query, cache.key, cache.value, mask
)
```

`K/V` 的形状是 `[B,H,N_total,D_h]`。旧 K/V 后面还要被新 Query 读取，因此保存；旧 Query 已经完成查询，不需要缓存。`past_len=3、new_len=2` 时，新 Query 的绝对位置为 `3、4`，Key 的位置为 `0..4`；第一个新 Query 不能看位置 4，第二个可以。对应比较语句在 `day03_rope_kv_cache.py:167`。

**边界：**当前 [`sample_tiny_gpt.py:19-27`](../assignment1_basics/sample_tiny_gpt.py#L19) 每生成一个 token 都把最近的上下文重新送入完整模型；没有调用 `KVCache` 或 `append_kv_cache`。Day 3 的 cache 等价性测试通过，不等于小 GPT 已接入 cache。KV cache 可作为后续推理优化，不影响目前训练结果的正确性。

## 5. 证据与自测

- Assignment 1 的 Attention 相关测试：`4 passed`（`tests/test_model.py -k attention`）。
- Day 3 RoPE/KV cache 测试：`12 passed`（`stage2_5/tests/test_day03_rope_kv_cache.py`）。
- Day 3 记录的整段与逐 token 输出最大差值：`5.960464477539063e-08`，见 [`Day03_实验记录.md`](Day03_实验记录.md)。
- 小 GPT 当前在 CPU 上训练至 2000 步；这不能写成“单 GPU 训练”。

不看代码试答：

1. `mask` 在 softmax 前变成 `-inf` 的是哪些位置？为什么剩余权重仍和为 1？
2. 为什么 KV cache 沿 `dim=-2` 追加，而不是沿最后一维追加？
3. 当前小 GPT 的生成是否真的用了 KV cache？指出证据。
