# Stage 2.5 Day 3 实验记录

## 带练记录（先填）

- 今天新用的 API：切片、`torch.stack`、`flatten`、`arange`、`repeat_interleave`、`torch.cat`、broadcasting
- 最高求助等级：`H1`
- 我做的单变量修改：
- 修改前的预测：
- 实际结果：
- 明天要脱离完整答案重写的函数：`make_cached_causal_mask`

> 2026-11-18：按本人要求清空之前由 AI 整块生成且含重复类的 Day 3 实现，改为六个小步骤重新完成。


> 完成日期：2026-11-19

## 1. Warm-up

`[1,0]` 旋转 90 度后：

`[0,1]`（数值计算中第一项约为 `6.12e-17`）。

旋转前后的 norm：

不变，都为 `1`。

生成长度 5 时，无 cache 和有 cache 的 token 投影数：

无 cache 为 `15`，有 cache 为 `5`。

为什么缓存 K/V 但不缓存过去 Q：

Q 是当前查询，完成本次输出后不再需要；以后每个新 Q 都会再次使用历史 K/V。

cache 长度为 5 时新 token 的 RoPE 位置：

`5`。

## 2. RoPE 实现

### Rotate Half

输入输出规则：每对 `[x0,x1] -> [-x1,x0]`；`(2,3,8)` 经拆分、stack、flatten 后回到 `(2,3,8)`。

实现方法：偶数/奇数位置切片，`stack([-odd,even], dim=-1)`，再合并最后两轴。

### Cos/Sin Cache

频率和位置如何组合：`positions[:,None] * inv_frequency[None,:]`，由 `(N,1)` 与 `(1,D/2)` 广播得到 `(N,D/2)`。

为什么每个 cos/sin 值重复两次：每对相邻特征使用同一个旋转角度，所以沿最后一维各重复 2 次。

### Apply RoPE

形状广播过程：按 `positions` 取表得到 `[N,D]`，增加两个轴成为 `[1,1,N,D]`，广播到 `[B,H,N,D]`。

为什么位置 0 不改变向量：位置 0 的角度全为 0，因此 `cos=1`、`sin=0`。

## 3. KV Cache 实现

prefill 时的 cache 形状：

`key/value = [B,H,N,D_h]`；本次 demo 中 `key = (2,4,6,4)`。

decode 时新 token 的位置如何得到：

保存拼接前的 `past_seq = cache.seq_len`，新 token 使用从 `past_seq` 开始的绝对位置。

新旧 K/V 如何合并：旧 `cache.key/value` 与新 K/V 分别沿 token 轴 `dim=-2` 使用 `torch.cat`；`seq_len` 从 key shape 自动读取。

decode causal mask 如何构造：query 使用绝对位置 `[past_len, ..., past_len+new_len-1]`，key 使用 `[0, ..., total_len-1]`，增加轴后比较 `key <= query`。曾把 `arange` 的 stop 错写为 `new_len`，导致 `arange(2,2)` 为空；已修正为 `past_len+new_len`。

## 4. 测试证据

```text
pytest 输出：
rotate_half: 1 passed, 11 deselected
build_rope_cache: 1 passed, 11 deselected
apply_rope / preserves_pair_norms: 2 passed, 10 deselected
append_kv_cache: 1 passed, 11 deselected
cached_causal_mask: 1 passed, 11 deselected
full Day 3 suite: 12 passed
```

```text
full output shape：(2, 6, 16)
full weights shape：(2, 4, 6, 6)
full cache key shape：(2, 4, 6, 4)
cache lengths：[1, 2, 3, 4, 5, 6]
full vs cached maximum error：5.960464477539063e-08
```

## 5. 必做实验

### A. RoPE 保持范数

观察：

二维特征对旋转前后的范数在浮点精度内一致。

解释：

RoPE 对每个特征对执行旋转，旋转改变方向但不改变长度。

### B. Full vs Cached

最大绝对误差：

`5.960464477539063e-08`

这能支持的结论：

在本测试中，逐 token KV Cache 计算与整段因果注意力的输出在浮点精度内一致。

### C. Cache 增长

观察到的长度：

`[1, 2, 3, 4, 5, 6]`

解释：

每输入一个新 token，就把它的 K/V 沿 token 轴追加到 cache。

### D. 重复计算

无 cache 投影 token 数：

`15`

有 cache 投影 token 数：

`5`

不能由此直接得出的结论：

不能只根据输出一致或投影次数就声称实际运行更快；还需测量耗时、显存和不同序列长度。

## 6. 今日结论

我能从实验支持的结论：

RoPE 保持特征对范数；缓存实现的结果与整段计算一致；cache 会随新 token 逐步增长。

我不能从实验支持的结论：

未进行性能基准测试，因此不能声称具体加速比或显存收益。

仍未解决的问题：

后续可在更长序列上补充耗时与显存对照。
