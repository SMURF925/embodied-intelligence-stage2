# Day 6：BPE Tokenizer 学习笔记

> 学习日期：2026-09-11  
> 主题：Tokenizer 输入链路、BPE 合并、Encode/Decode、词表大小与 Action Tokenizer

## 1. 今天的目标

- 区分 tokenizer、token、token ID 和 embedding。
- 理解 BPE 如何从基本符号反复合并出子词 token。
- 区分 tokenizer 训练、encode 和 decode。
- 理解词表大小的计算与表达权衡。
- 将文本 tokenizer 的思想联系到 VLA 的 action tokenizer。

## 2. 文本进入 Transformer 的链路

```text
原始字符串
→ Tokenizer 切分并编号
→ Token IDs
→ Embedding Lookup
→ Token Embeddings
→ Transformer
```

- Tokenizer：把字符串切成离散 token，并用固定词表映射为整数 ID。
- Token：文本片段，可能是字节、字符、子词、单词、标点或带空格的片段。
- Token ID：token 在词表中的整数索引，不是语义向量，数值大小不表示重要程度。
- Embedding：根据 token ID 查询得到的连续向量，是 Transformer 真正处理的表示。

需要修正：“Tokenizer 把单词转换成 ID”过于狭窄。准确说法是“Tokenizer 把字符串切分为 token，再映射成 token IDs”。

## 3. BPE 训练

BPE 的核心循环：

```text
从基本字符或字节开始
→ 统计所有相邻符号对的频率
→ 合并最高频的相邻符号对
→ 更新语料表示
→ 重复直到达到目标词表大小或合并次数
```

训练语料：

```text
robot
robots
robotic
```

初始：

```text
r o b o t
r o b o t s
r o b o t i c
```

初始并列出现三次的相邻对：

```text
r o
o b
b o
o t
```

规定并列时选择最靠左的 pair，则三次 merge 为：

```text
1. r + o   → ro
2. ro + b  → rob
3. rob + o → robo
```

`robotic` 的变化：

```text
r o b o t i c
→ ro b o t i c
→ rob o t i c
→ robo t i c
```

BPE 训练得到两个主要产物：

```text
1. Token 词表与固定 ID 映射
2. 有顺序的 merge 规则
```

需要修正：BPE 不是任意合并“相邻字符”，而是在当前符号序列中合并统计上最高频的相邻符号对；后续符号也可能已经是多字符子词。

## 4. Encode 与 Decode

```text
Encode：字符串 → 按固定规则切分 → tokens → token IDs
Decode：token IDs → token 字符串 → 按顺序拼回文本
```

Tokenizer 训练阶段会从语料学习词表和 merge 规则；encode 新文本时只应用已经学好的规则，不会重新训练。

模型训练完成后不能在推理时随意改变 merge 规则或 ID 映射，因为：

```text
Tokenizer 词表中的 ID
↔ Embedding 表对应行
↔ 输出层对应类别
```

如果临时创建或重排 token，模型没有对应的已训练 embedding 和输出权重，原有 ID 的意义也会错位。

## 5. 词表大小的权衡

| 词表 | 优点 | 问题 |
|---|---|---|
| 较小 | Embedding 和输出类别较少；基础符号覆盖能力强；单个 token 通常有更多训练样本 | 单词被切得较碎，token 序列变长；Attention 成本和自回归生成步数增加 |
| 较大 | 常见词或片段可用更少 token 表示，序列更短 | Embedding 表和输出层变大；罕见 token 样本稀少、表示学习不充分；输出分类更复杂 |

Embedding 参数量近似为：

```text
vocab_size × d_model
```

需要修正：词表太小时变长的是 token 序列，不是每个 token embedding 的向量维度。向量维度通常由 `d_model` 决定。

## 6. Action Tokenizer 与 VLA/WAM

离散 action tokenizer 的典型流程：

```text
连续机器人动作
→ 量化或编码
→ Action Token IDs
→ Transformer 预测
→ Action Decoder
→ 可执行的连续控制量
```

动作区间划分的权衡：

- 区间太宽、词表太小：类别少、较容易学习，但量化误差大，动作不够精细；跨区间切换时还可能出现跳变或抖动。
- 区间太细、词表太大：精度潜力较高，但类别多、数据稀疏、输出层和学习难度增加。

时间粒度的权衡：

- 单步动作 token：能频繁结合新观测重新决策，响应快；但生成步数多、推理频率要求高。
- 动作轨迹 token 或 action chunk：一次生成多个动作，减少生成步骤、动作可能更连贯；但执行期间环境变化时重新规划较慢。

因此，action tokenizer 的离散精度、词表大小和时间粒度会共同影响：

```text
控制精度
+ 计算成本
+ 响应延迟
+ 环境变化后的重新规划速度
```

并非所有 VLA/WAM 都离散化动作；其他路线还包括连续回归、diffusion action head 和 flow matching。

## 7. 今日自测修正版

1. Tokenizer 将字符串切成 token 并映射成 token IDs；token ID 是词表索引；Embedding 层再把 ID 转成连续向量。顺序是 `字符串 → token IDs → embeddings`。
2. BPE 每一步合并当前最高频的相邻符号对，训练完成后得到 token 词表/ID 映射与有顺序的 merge 规则。
3. Encode 把字符串转换成 token IDs；Decode 把 token IDs 转回字符串。推理时不能随意改变规则，因为 tokenizer ID 必须与模型已训练的 Embedding 表和输出层保持一致。
4. 词表太小会使 token 序列变长并增加 Attention 和生成成本；词表太大会增大 Embedding/输出层，并使稀有 token 学习不充分。
5. Action tokenizer 的设计决定动作量化误差、输出类别数、生成步数和重新规划频率，因此影响控制精度、计算成本、响应延迟和环境适应速度。

## 8. 今日 5 句话

1. Tokenizer 把字符串切成 token 并映射为 token IDs，Embedding 层再把 IDs 转成 Transformer 能处理的连续向量。
2. BPE 从字符或字节等基本符号开始，反复合并当前最高频的相邻符号对，最终得到词表和有序 merge 规则。
3. Encode 应用固定规则把文本变成 token IDs，Decode 查询固定词表把 IDs 拼回文本，模型训练后不能随意更换规则和 ID。
4. 小词表参数少但序列长，大词表序列短但 Embedding/输出层大且稀有 token 难以充分学习。
5. Action tokenizer 的量化粒度和时间粒度会同时影响 VLA 的控制精度、推理成本、动作连贯性和重新规划速度。

## 9. 需要复习的薄弱点

### 9.1 Tokenizer 处理的是字符串，不只是单词

一个 token 可能是完整单词，也可能是子词、字符、字节、标点或包含空格的文本片段。

### 9.2 BPE 合并条件要说完整

不能只说“合并相邻字符”，应说：

```text
合并当前语料中最高频的相邻符号对。
```

### 9.3 序列长度与 embedding 维度要区分

```text
词表小 → 一个单词需要更多 token → seq_len 变长
d_model → 决定每个 token embedding 的向量长度
```

### 9.4 固定 tokenizer 的模型原因

不能只说重新训练浪费时间；核心原因是 token IDs 必须与已训练的 Embedding 表行和输出层类别保持固定对应关系。

## 10. 过关判断

Day 6 基本过关。已经能够手算 BPE merge、区分 encode/decode、说明词表大小权衡并联系 action tokenizer。下一次开始前重点复述“最高频相邻符号对”和“词表小时变长的是序列，而不是 embedding 维度”。
