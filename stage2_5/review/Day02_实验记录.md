# Stage 2.5 Day 2 实验记录

> 完成日期：2026-11-16

## 1. Warm-up

`[1,3,8]` 拆成 2 个 head 后的形状：`[1,2,3,4]`，分别表示
`[batch, heads, seq_len, head_dim]`。

token 0 在两个 head 中的数值：head 0 是 `[0,1,2,3]`，head 1 是 `[4,5,6,7]`。

reshape 后还要 transpose 的原因：先 reshape 得到 `[B,N,H,D_h]`，
再把 head 维换到 sequence 维前面，得到 Day 1 Attention 需要的 `[B,H,N,D_h]`。

split 再 merge 后的结果：与原张量完全相等。reshape 和 transpose 只重组数据，
没有丢失或修改数值，merge 执行反向操作后可以恢复。

## 2. 实现说明

### Split Heads

形状变化：`[B,N,D] -> [B,N,H,D_h] -> [B,H,N,D_h]`。

使用的操作：先用 `reshape` 把 `D` 拆成 `H * D_h`，再用 `transpose(1,2)` 交换
sequence 和 head 维度。

### Merge Heads

形状变化：`[B,H,N,D_h] -> [B,N,H,D_h] -> [B,N,D]`。

为什么要先 transpose：必须先把 token 维放回 head 维前面，再合并后两维，
否则会把不同 token 与 head 的数值顺序混在一起。`contiguous()` 用于在 transpose 后整理内存布局。

### Forward

Q/K/V 如何得到：同一个输入 `X` 分别经过 `q_proj`、`k_proj`和 `v_proj` 三个可学习线性层。

计算顺序：`X -> Q/K/V projection -> split heads -> causal attention -> merge heads -> out_proj`。

缩放使用 `head_dim` 而非 `d_model` 的原因：每个 head 内的 Q/K 点积只对 `head_dim`
个数求和。本实验中 `head_dim=12/3=4`，因此缩放因子是 `1/sqrt(4)`。

## 3. Shape Trace

```text
X：[2,5,12]
Q/K/V 投影后：各为 [2,5,12]
Q/K/V 拆头后：各为 [2,3,5,4]
weights：[2,3,5,5]
attention output：[2,3,5,4]
merge 后：[2,5,12]
out_proj 后：[2,5,12]
```

## 4. 测试证据

```text
.......                                                                  [100%]
7 passed in 1.04s
```

```text
demo 输出中的 output shape：(2, 5, 12)
weights shape：(2, 3, 5, 5)
row sums：所有 batch、head 和 Query 的行和都为 1
```

## 5. 必做实验

### A. 比较不同 Head

head 0 权重：`[0.1786, 0.1673, 0.2103, 0.2293, 0.2144]`

head 1 权重：`[0.2642, 0.2332, 0.1818, 0.1466, 0.1741]`

观察和解释：两个 head 读取同一批输入 token，但使用不同的 Q/K 投影子空间，
因此得到不同匹配分数和权重。当前参数只是随机初始化，这不证明它们已学会不同语义功能。

### B. Mask 广播

所有 head 的未来权重是否为 0：是，单元测试已检查所有 batch 和 head 的上三角权重。

所有行的权重和是否为 1：是，demo 的 row sums 全部为 1。

这能支持的结论：`[N,N]` 的 causal mask 能广播到 `[B,H,N,N]`，
对所有 batch 和 head 禁止读取未来，同时 softmax 仍在 Key 维度完成归一化。

## 6. 今日结论

我能从实验支持的结论：

- 多头 Attention 沿投影后的特征维度拆分，不是把 token 分组。
- 每个 head 都能看到所有允许的 token，并在自己的 Q/K/V 子空间中计算。
- 不同 head 可以产生不同权重，合并后再由 `out_proj` 混合。
- split 和 merge 是可逆的形状重组，不应改变或丢失数值。

我不能从实验支持的结论：不能根据随机初始化后的两组不同权重，
就声称某个 head 已学会语法、指代或其他特定语义功能，也不能证明 head 越多效果必然越好。

仍未解决的问题：当前模块还没有位置信息，生成时也会重复计算过去 token 的 K/V。
Day 3 将实现 RoPE 与 KV Cache。
