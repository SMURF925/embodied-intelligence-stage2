# Stage 2.5 Day 4 实验记录

## 带练记录（先填）

- 今天新用的 API：`bytes`、`Counter.update`、`zip`、`range`、`min(key=...)`、`enumerate`、`bytes.join`、`bytes.decode`、`sum`、`all`
- 最高求助等级：`H3`（实验统计部分由 AI 直接补全；BPE 核心函数按步骤完成）
- 我做的单变量修改：固定语料，只改变 `num_merges = 0/10/30/60`
- 修改前的预测：merge 增多后序列会变短，但语料可能提前无 pair 可合并
- 实际结果：平均 token 数从 `13.33` 降到 `1.0`；实际 merge 在 `29` 次饱和；所有设置都能无损往返
- 明天要脱离完整答案重写的函数：`decode`


> 完成日期：2026-11-19

## 1. 手算 Warm-up

`abababab` 的 `(a,b)` 和 `(b,a)` 频次：

`(a,b) = 4`，`(b,a) = 3`。

第一次 merge 后的序列：

4 个新 token，即 `[ab,ab,ab,ab]`。

## 2. 实现

相邻对统计规则：

逐条文本在自己的 token 序列内统计，不跨文本边界。

重叠 pair 的处理：

从左到右扫描且不重叠；匹配后一次消耗两个 token。

频次并列的规则：

先选频次最高的 pair；并列时选 token ID 字典序最小的 pair。

encode/decode 过程：

`train` 统计并学习 merge 规则；`encode` 只按学到的顺序应用规则；`decode` 先取回并拼接所有 bytes，再统一做 UTF-8 decode。

## 3. 测试

```text
pytest：
5 passed in 0.01s
```

## 4. 词表对照

| merges | vocab size | average tokens | bytes/token | round trip |
|---:|---:|---:|---:|---|
| 0 | 256 | 13.33 | 1.00 | True |
| 10 | 266 | 7.33 | 1.82 | True |
| 30 | 285 | 1.00 | 13.33 | True |
| 60 | 285 | 1.00 | 13.33 | True |

## 5. 结论

实验能支持：

在这份固定小语料上，merge 增多会缩短编码序列、提高 bytes/token，且编解码仍然可逆。

实验不能支持：

不能证明词表越大语言模型越好，也不能证明对未见文本有相同压缩效果。

错误或边界情况：

`60` 只是请求的最大 merge 数；当每条训练文本都已压缩到 1 个 token 时，没有相邻 pair，因此实际在 29 条规则后停止。这是对当前训练语料饱和，不代表全局最优。
