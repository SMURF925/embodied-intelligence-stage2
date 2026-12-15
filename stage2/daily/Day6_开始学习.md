# Day 6：BPE Tokenizer

> 今日目标：理解 tokenizer 为什么存在，以及 BPE 怎么从字符逐步合并成 token。今天重点是“文字如何变成模型能处理的 token id”。

## 1. 今天要回答的问题

```text
为什么 Transformer 不直接处理原始文字？
BPE tokenizer 怎么训练？
encode 和 decode 分别做什么？
词表大小会影响什么？
```

## 2. 今日资料

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

建议看 CS336 tokenizer / BPE 相关内容。如果时间有限，先完成本文档里的手算例子。

## 3. 2 小时安排

### 0-20 分钟：tokenizer 的位置

语言模型输入链路：

```text
原始文本 -> tokenizer -> token ids -> embedding -> Transformer
```

Transformer 真正接收的是向量，不是文字。

所以 tokenizer 的任务是：

```text
把字符串切成离散 token，并映射成整数 id。
```

例子：

```text
"robot picks up cup"
-> ["robot", " picks", " up", " cup"]
-> [15432, 8921, 705, 11290]
```

### 20-55 分钟：BPE 训练直觉

BPE 的核心：

```text
从字符级开始，反复合并最常出现的相邻符号对。
```

小语料：

```text
low
lower
newer
wider
```

初始可以看成字符：

```text
l o w
l o w e r
n e w e r
w i d e r
```

如果 `l o` 最常一起出现，就合并：

```text
lo w
lo w e r
n e w e r
w i d e r
```

如果 `lo w` 最常一起出现，再合并：

```text
low
low e r
n e w e r
w i d e r
```

如果 `e r` 常一起出现，再合并：

```text
low
low er
n e w er
w i d er
```

BPE 训练得到的是：

```text
合并规则表 + token 词表
```

### 55-80 分钟：encode / decode

Encode：

```text
文本 -> 按 BPE 规则切分 -> token ids
```

Decode：

```text
token ids -> token 字符串 -> 拼回文本
```

注意：

```text
token 不一定等于一个词。
一个词可能被拆成多个 token。
一个 token 也可能包含空格或词的一部分。
```

### 80-105 分钟：词表大小的影响

词表太小：

- 很多词会被拆得很碎。
- 序列变长，attention 计算更贵。
- 罕见词也能表示，但效率低。

词表太大：

- embedding 表和输出分类层更大。
- 稀有 token 学得不充分。
- 可能浪费参数。

直觉：

```text
词表大小是在“序列长度”和“每个 token 的表达粒度”之间取平衡。
```

### 105-120 分钟：联系 VLA / WAM

VLA / WAM 里不只文本要 token 化：

- 文本指令：language tokens。
- 图像 patch：vision tokens。
- 视频 latent patch：spacetime tokens。
- 动作：action tokens 或连续动作 head。

关键问题：

```text
如果动作也被 token 化，动作 tokenizer 的设计会直接影响机器人控制精度。
```

## 4. 今日输出物

### 4.1 BPE 手算

用这个语料手算 3 次 merge：

```text
robot
robots
robotic
```

第 1 次 merge：

第 2 次 merge：

第 3 次 merge：

### 4.2 encode / decode 解释

```text
Encode：
Decode：
```

### 4.3 词表大小对比

| 词表大小 | 优点 | 问题 |
|---|---|---|
| 较小 |  |  |
| 较大 |  |  |

### 4.4 和 VLA / WAM 的关系

```text
Tokenizer 对 VLA / WAM 重要，因为：
```

## 5. 今日自测

1. tokenizer 输出的是文字还是 token id？
2. BPE 每一步合并的是什么？
3. encode 和 decode 有什么区别？
4. 词表太小会带来什么问题？
5. 为什么 action tokenizer 对 VLA 很重要？

## 6. 过关标准

- 能手算 3 次 BPE merge。
- 能解释 encode/decode。
- 能说出词表大小的 trade-off。
- 能把 tokenizer 和 action token 联系起来。
