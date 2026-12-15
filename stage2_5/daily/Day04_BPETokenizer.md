# Stage 2.5 Day 4：BPE Tokenizer From Scratch

> 入口原则：先手算 3 次 merge，再写代码。今天实现 byte-level BPE，不依赖中文分词器。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 4`，先看 `bytes`、列表和 `Counter` 的完整例子；然后再进入 BPE `TODO`。

## 1. 今天要解决的问题

Transformer 只接收整数 token ID。BPE 从 256 个原始 byte 开始，反复合并语料中最常见的相邻 token 对：

```text
语料 -> UTF-8 bytes -> 统计相邻对 -> 合并最高频对 -> 重复
```

例如 `abababab`：

```text
初始：[a,b,a,b,a,b,a,b]
最高频：(a,b)
第 1 次 merge：[ab,ab,ab,ab]
第 2 次可能 merge：[abab,abab]
第 3 次可能 merge：[abababab]
```

## 2. 为什么从 byte 开始

- 所有文本都可以编码为 UTF-8 bytes；
- 初始词表固定为 0-255；
- 不需要 unknown token 才能表示新字符；
- 中文字符通常占多个 byte，训练后可将常见 byte 序列合并。

## 3. 必须固定的规则

```text
统计范围：每条文本内部，不跨文档边界
重叠 merge：从左到右、不重叠
频次并列：选 token ID 对字典序最小的一对
encode：严格按训练时的 merge 顺序应用
decode：将每个 token 对应的 bytes 拼接后再做 UTF-8 decode
```

## 4. 开始前手算

对 `abababab` 回答：

1. `(a,b)` 出现几次？
2. `(b,a)` 出现几次？
3. 将 `(a,b)` 从左到右合并后还有多少 token？
4. 为什么 `decode(encode(text))` 必须等于原文？

## 5. 代码作业

打开 `stage2_5/labs/day04_bpe.py`，依次完成：

```text
count_pairs
merge_pair
ByteBPETokenizer.train
ByteBPETokenizer.encode
ByteBPETokenizer.decode
```

分步测试：

```bash
pytest -q stage2_5/tests/test_day04_bpe.py -k "count or merge"
pytest -q stage2_5/tests/test_day04_bpe.py -k round_trip
pytest -q stage2_5/tests/test_day04_bpe.py
python -m stage2_5.labs.day04_bpe
```

## 6. 必做实验

在同一小语料上分别训练 `0/10/30/60` 次 merge，记录：

```text
词表大小
平均 token 数
压缩比 = byte 数 / token 数
encode/decode 是否完全往返
```

不能只根据小语料宣称“词表越大模型越好”；本实验只能直接支持序列长度和可逆性结论。

## 7. 资料

- CS336 Assignment 1：https://github.com/stanford-cs336/assignment1-basics
- CS336 课程：https://cs336.stanford.edu/
- BPE 原始 NMT 论文：https://arxiv.org/abs/1508.07909

## 8. 验收

- 所有 Day 4 测试通过；
- 中英文和特殊字符均能 round trip；
- 记录 merge 规则与长度对照；
- 填写 `stage2_5/review/Day04_实验记录.md`。
