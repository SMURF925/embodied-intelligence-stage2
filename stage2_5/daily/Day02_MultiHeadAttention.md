# Stage 2.5 Day 2：Multi-Head Causal Self-Attention

> 今日目标：把 Day 1 的 Attention 变成拥有可学习 Q/K/V 投影的多头自注意力模块。

## 1. 今日验收

- 能手算 `head_dim = d_model / num_heads`；
- 能写出 head split 和 merge；
- 能完成 Q/K/V 可学习投影；
- 能调用 Day 1 Attention 完成 causal self-attention；
- 能解释 `[B,N,D] -> [B,H,N,D_h] -> [B,N,D]`；
- 全部 Day 2 测试通过；
- 完成一份实验记录。

## 2. 今天的完整数据流

以 `B=2, N=5, D=12, H=3, D_h=4` 为例：

| 步骤 | 操作 | 形状 |
|---|---|---|
| 1 | 输入 `X` | `[2,5,12]` |
| 2 | `q_proj/k_proj/v_proj` | 各为 `[2,5,12]` |
| 3 | split heads | 各为 `[2,3,5,4]` |
| 4 | Attention weights | `[2,3,5,5]` |
| 5 | 每个 head 的输出 | `[2,3,5,4]` |
| 6 | merge heads | `[2,5,12]` |
| 7 | `out_proj` | `[2,5,12]` |

## 3. 为什么称为 Self-Attention

Q/K/V 都来自同一个输入 `X`：

```text
Q = q_proj(X)
K = k_proj(X)
V = v_proj(X)
```

如果 Q 来自一组输入，K/V 来自另一组输入，则通常称为 cross-attention。
今天只实现 causal self-attention。

## 4. 作业顺序

### 第一步：只完成 split / merge

打开：

```text
stage2_5/labs/day02_multihead_attention.py
```

先只完成：

```text
split_heads
merge_heads
```

要求：

- `split_heads`: `[B,N,D] -> [B,H,N,D_h]`；
- `merge_heads`: `[B,H,N,D_h] -> [B,N,D]`；
- merge 前注意 transpose 后的内存布局；
- 不要写固定的 batch 或 sequence 长度。

运行：

```bash
pytest -q stage2_5/tests/test_day02_multihead_attention.py -k "split or merge"
```

### 第二步：完成 forward

计算顺序：

```text
1. 检查 X 形状
2. q_proj/k_proj/v_proj
3. split_heads
4. 生成 [N,N] causal mask（如果没有传入 mask）
5. 调用 Day 1 scaled_dot_product_attention
6. merge_heads
7. out_proj
8. 返回 output 和 weights
```

限制：

- 继续复用 Day 1 的手写 Attention；
- 不调用 `torch.nn.MultiheadAttention`；
- 不调用 PyTorch 内置 SDPA；
- 不在 forward 中新建 `nn.Linear`；
- 不把 head 数或 sequence 长度写死。

运行：

```bash
pytest -q stage2_5/tests/test_day02_multihead_attention.py
python stage2_5/labs/day02_multihead_attention.py
```

## 5. 必做实验

### A. Shape Trace

记录 `X/Q/K/V/split Q/weights/merged/output` 的形状，并解释哪一步引入了 head 维度。

### B. 比较不同 Head

打印同一 Query 在 head 0 和 head 1 的权重。观察它们是否相同。

仅凭随机初始化可以证明“不同 head 能产生不同权重”，
但不能证明它们已学会不同语义功能。

### C. Mask 广播

检查每个 batch、每个 head 的未来位置权重都是 0，并记录每行权重和。

## 6. 常见错误

- `d_model` 不能被 `num_heads` 整除；
- 只 reshape，忘记 transpose；
- merge 时忘记先把 `N` 放回 `H` 前面；
- 用 `sqrt(d_model)` 缩放，而不是 `sqrt(head_dim)`；
- softmax 沿 head 维度计算；
- 只在 head 0 使用 mask；
- 忘记最后的 `out_proj`。

## 7. 完成后记录

填写：

```text
stage2_5/review/Day02_实验记录.md
```

完成标准是“代码 + 测试 + 解释”三者都具备，不是只看到测试全绿。
