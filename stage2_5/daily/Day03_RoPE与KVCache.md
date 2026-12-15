# Stage 2.5 Day 3：RoPE 与 KV Cache

> 今日目标：实现 RoPE，再用数值等价测试证明 cached decode 没有改变模型输出。

> 代码前置：先完成 [Day 2.5 张量操作预备课](Day02_5_PyTorch张量操作预备课.md)，再运行 `python -m stage2_5.labs.api_warmups 3`。不熟悉 API 时按 [H1/H2/H3](../Stage2.5_带练学习法与API地图.md) 求助，不要求闭卷完成。

## 1. 今日验收

- 实现特征对的 90 度旋转 `rotate_half`；
- 生成多频率 RoPE cos/sin cache；
- 对 Q/K 应用指定位置的 RoPE；
- 实现 prefill 和逐 token cached decode；
- 证明 full forward 与 cached decode 输出近似相等；
- 记录 cache 增长和重复投影数量。

## 2. 作业文件

```text
stage2_5/labs/day03_rope_kv_cache.py
```

今天依次完成六个小步骤：

```text
rotate_half
build_rope_cache
apply_rope
append_kv_cache
make_cached_causal_mask
RoPECachedSelfAttention.forward
```

不要一次索要整个 `forward`。每完成一步就运行对应测试；前五步是短函数，最后一步只负责组装已经通过测试的零件。

## 3. 第一步：rotate_half

对每对特征：

```text
[x0,x1] -> [-x1,x0]
```

四维例子：

```text
[1,2,3,4] -> [-2,1,-4,3]
```

这相当于每对特征旋转 90 度。随后使用：

```text
rotated = x * cos + rotate_half(x) * sin
```

就可以完成任意角度的旋转。

单独测试：

```bash
pytest -q stage2_5/tests/test_day03_rope_kv_cache.py -k rotate_half
```

## 4. 第二步：RoPE cos/sin Cache

生成：

```text
cos: [max_seq_len, head_dim]
sin: [max_seq_len, head_dim]
```

每对相邻特征共享同一角度，所以频率数量是 `head_dim / 2`，
然后将每个 cos/sin 值重复两次。

提示顺序：

```text
pair indices -> inverse frequencies -> positions -> outer product angles
-> cos/sin -> repeat each value twice
```

测试：

```bash
pytest -q stage2_5/tests/test_day03_rope_kv_cache.py -k rope
```

## 5. 第三步：应用指定位置

`x` 形状为 `[B,H,N,D_h]`，`positions` 形状为 `[N]`。
从 cos/sin cache 取出对应位置后，要扩展 batch 和 head 维：

```text
[N,D_h] -> [1,1,N,D_h]
```

这样就能广播到所有 batch 和 head。

## 6. 第四步：Cached Forward

在组装完整 forward 前，先完成两个来自 Day 2.5 的短函数：

```text
append_kv_cache：沿 token 轴 -2 追加新 K/V
make_cached_causal_mask：用绝对位置和广播生成 [N_new,N_total]
```

单独测试：

```bash
python -m pytest stage2_5/tests/test_day03_rope_kv_cache.py -k "append_kv or cached_causal_mask" -q
```

对输入 `x: [B,N_new,D]`：

```text
1. Q/K/V projection 和 split heads
2. past_len = cache.seq_len，无 cache 时为 0
3. positions = past_len ... past_len + N_new - 1
4. 对 Q/K 应用 RoPE
5. 将新 K/V 追加到旧 cache
6. 生成 [N_new, total_len] 的 causal mask
7. 新 Q 关注全部 cached K/V
8. merge heads 并 out_proj
9. 返回 output、weights 和 new_cache
```

通用 causal mask 的判断是：

```text
key_position <= query_absolute_position
```

这比直接生成 `[N_new,N_new]` 下三角更通用，因为 decode 时 Key 长度包含过去 cache。

## 7. 分步测试

```bash
pytest -q stage2_5/tests/test_day03_rope_kv_cache.py -k rope
pytest -q stage2_5/tests/test_day03_rope_kv_cache.py -k cache
pytest -q stage2_5/tests/test_day03_rope_kv_cache.py
```

最后运行：

```bash
python -m stage2_5.labs.day03_rope_kv_cache
```

## 8. 最重要的等价性检查

对同一段输入：

```text
路线 A：整段一次 causal forward
路线 B：每次输入 1 个 token，持续追加 KV Cache
```

拼接路线 B 每一步的 output 后，应与路线 A 近似相等。
误差应只来自浮点计算顺序，不应是明显的数值差异。

## 9. 必做实验

### A. RoPE 保持范数

比较旋转前后每对特征的 L2 norm。

### B. Full vs Cached

记录两条路线输出的最大绝对误差。

### C. Cache 增长

记录逐 token decode 时 cache 长度是否为 `1,2,3,...`。

### D. 重复计算

对长度 `N` 的逐 token 生成：

```text
无 cache 重复投影 token 数：1+2+...+N = N(N+1)/2
有 cache 投影 token 数：N
```

这是理论计数，运行时还会受矩阵大小、设备和内存访问影响。

## 10. 完成后

填写：

```text
stage2_5/review/Day03_实验记录.md
```

我会检查公式、位置 offset、cache 形状和 full/cached 数值等价性。
