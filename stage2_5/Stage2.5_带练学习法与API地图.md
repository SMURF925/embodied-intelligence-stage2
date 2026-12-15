# Stage 2.5 带练学习法与 API 地图

> 这不是闭卷编程考试。你不需要提前背会 PyTorch，查文档、问 AI、参考答案都属于正常学习过程。
>
> 真正目标是：看到输入与目标 shape 后，逐渐知道该进行拼接、切分、转置、广播还是矩阵乘法。

## 1. 原计划的问题

之前的顺序是：

```text
概念 -> 直接补完整 TODO -> 测试
```

这隐含假设你已经熟悉 `torch.cat`、`reshape`、`permute`、广播等 API。现在改成：

```text
概念和 shape
-> 当天 3～5 个 API 的完整小例子
-> 修改例子观察变化
-> 一行或两行的模仿练习
-> 主实验的分步 TODO
-> 测试与解释
-> 第二天 10 分钟重写
```

## 2. 每个 TODO 的六步法

### 第一步：暂时不写代码

先写四项：

```text
输入是什么：
输入 shape：
目标输出是什么：
目标 shape：
```

### 第二步：判断操作类型

只需先判断属于哪一类：

```text
拼接：cat
增加新轴并排放置：stack
改变轴的解释：reshape / view
交换轴：transpose / permute
选择部分元素：切片 / 索引
不同 shape 自动扩展：broadcasting
向量相似度：matmul
变成概率：softmax
屏蔽位置：masked_fill / where
```

函数名称忘记可以查。能判断操作类型比背名称重要。

### 第三步：运行最小例子

例子必须短，并打印输入和输出 shape：

```python
import torch

a = torch.randn(2, 3)
b = torch.randn(2, 4)
c = torch.cat([a, b], dim=1)

print(a.shape)
print(b.shape)
print(c.shape)
```

然后只改一个变量，例如把 `dim=1` 改成 `dim=0`，先预测是否会报错，再运行。

### 第四步：模仿相似例子

允许看着例子写。第一次照着写不算作弊，重点是能说明：

```text
为什么使用这个 API？
dim 为什么是这个数字？
输入和输出 shape 怎样变化？
```

### 第五步：完成主 TODO

先按伪代码逐行完成，每写一小步就打印或断言 shape，不要求一次写完。

### 第六步：次日重写

第二天用 10 分钟重新写核心函数：

- API 名称忘了可以查文档；
- 不直接复制整个函数；
- 写不出时记录卡在哪一类操作。

## 3. 向 AI 求助的三级阶梯

### H1：只要 API 和最小例子

```text
不要直接给这个 TODO 的完整代码。
先写出输入和目标 shape，再告诉我需要哪两个 PyTorch API。
每个 API 给一个不超过 8 行的独立例子。
```

### H2：要步骤和伪代码

```text
仍然不要给最终代码。
请按 shape 变化给我伪代码，并告诉我每一步应该打印什么。
```

### H3：看完整答案

```text
我已经尝试并记录了卡点。现在给完整答案，逐行标注输入/输出 shape，
并给我一个只改一个变量的验证实验。
```

使用 H3 完全可以，但当天还要做两件事：

1. 改一个维度、参数或输入，预测结果后运行；
2. 第二天不看完整答案重写一次。

## 4. 什么才算“学会”

不要求：

- 默写所有 PyTorch 函数名；
- 永远不查文档；
- 第一次就独立完成整个模块。

要求：

- 能写出关键张量的 shape；
- 能说出这一步属于哪类操作；
- 参考答案后能逐行解释；
- 能通过一个改动实验验证理解；
- 隔天能重新完成核心部分，必要时只查 API 文档。

## 5. Day 3-15 API 地图

每天只预习本行，不需要一次学完整张表。

Day 3-15 的完整可运行小例子统一放在：

```text
stage2_5/labs/api_warmups.py
```

进入某一天前，例如 Day 5：

```bash
python -m stage2_5.labs.api_warmups 5
```

先读对应的 `day05()`，预测输出 shape，运行后只改一个变量。这个文件没有作业 `TODO`，可以放心阅读全部代码。

| Day | 当天只需熟悉的 API / Python 工具 | 用途 |
|---:|---|---|
| 2.5 | `shape`、切片、`cat`、`stack`、`reshape`、`permute`、广播 | 张量操作地基 |
| 3 | `arange`、`repeat_interleave`、索引、`cat`、`matmul`、`masked_fill` | RoPE 与 KV Cache |
| 4 | `bytes`、`tuple`、`dict`、`Counter`、列表切片 | BPE，不以 PyTorch 为主 |
| 5 | `randint`、`nn.Embedding`、`ModuleList`、`cross_entropy`、`multinomial` | Tiny GPT |
| 6 | `named_parameters`、`.grad`、`clip_grad_norm_`、优化器、`autocast` | 训练工程 |
| 7 | `reshape`、`permute`、`Conv3d`、`ConvTranspose3d` | 视频与 3D patch |
| 8 | `linspace`、`cumprod`、`gather`、`randn_like`、`randperm` | 扩散加噪与条件打乱 |
| 9 | `dataclass`、`Path`、`json` | 真实 pipeline 审计 |
| 10 | 坐标网格、`argmin`、`bincount`、布尔索引 | Latent Action 聚类 |
| 11 | `state_dict`、`load_state_dict`、`cross_entropy`、`no_grad` | LAPA 三阶段 |
| 12 | `clamp`、`floor`、`cos`、`matmul`、`cat` | 动作分桶、DCT、Flow |
| 13 | `rand`、`randperm`、MSE、优化器循环 | Joint WAM |
| 14 | `clamp`、`relu`、`argmax`、`dataclass` | 闭环规划 |
| 15 | `dataclass`、`asdict`、`json`、`Path` | Baseline 证据报告 |

## 6. 每天约 2 小时的新节奏

```text
10 分钟：重写昨天的一个核心函数
15 分钟：概念和 shape 预测
25 分钟：当天 API 完整示例与单变量修改
20 分钟：一两行的模仿练习
35 分钟：主实验 TODO，可使用 H1/H2/H3
10 分钟：测试与排错
05 分钟：实验记录与求助等级
```

如果当天 API 很陌生，主实验可以拆成两天。学习进度按理解和证据计算，不按日历赶进度。

## 7. 实验记录新增三项

以后每天都补充：

```text
今天新用的 API：
我使用的最高求助等级：H0 / H1 / H2 / H3
明天要脱离答案重写的函数：
```

求助等级高不扣分；看完答案却无法解释 shape、没有做改动实验，才说明这一题还没学完。
