# Day 8：DDP 与 Scaling Law

> 今日目标：理解多卡训练为什么需要同步梯度，以及 Scaling Law 为什么能指导“小算力该训多大模型”。今天抓住“并行”和“匹配”两个词。

## 1. 今天要回答的问题

```text
DDP 的 all-reduce 在同步什么？
为什么 batch 可以随 GPU 数量放大？
Scaling Law 说参数、数据、算力之间有什么关系？
为什么小算力不适合硬训超大模型？
```

## 2. 今日资料

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

建议看 systems / distributed training / scaling law 相关内容。

## 3. 2 小时安排

### 0-35 分钟：DDP 是什么

DDP = Distributed Data Parallel。

直觉：

```text
每张 GPU 放一份相同模型；
不同 GPU 看不同 batch 数据；
各自算梯度；
然后把梯度同步平均；
最后每张 GPU 用相同平均梯度更新参数。
```

一步训练：

```text
GPU 1: data batch A -> gradient g1
GPU 2: data batch B -> gradient g2
all-reduce: average(g1, g2)
GPU 1 和 GPU 2 都用同一个平均梯度更新模型
```

为什么需要同步：

```text
如果不同 GPU 各自更新，模型参数很快就不一样了。
```

### 35-65 分钟：batch 为什么能放大

单卡：

```text
batch = 32
```

两卡 DDP：

```text
GPU 1 batch = 32
GPU 2 batch = 32
global batch = 64
```

每张卡只处理自己的局部 batch，但同步后相当于一次更新看到了更多数据。

注意：

```text
global batch 变大后，学习率、warmup、训练稳定性也要重新考虑。
```

### 65-100 分钟：Scaling Law 直觉

Scaling Law 关注：

```text
参数量 N
数据量 D
计算量 C
最终 loss / performance
```

核心直觉：

```text
模型大小、数据量和算力要匹配。
```

如果模型太大、数据太少：

```text
模型吃不饱，容易浪费参数。
```

如果模型太小、数据太多：

```text
数据很多，但模型容量不够。
```

如果算力有限却硬训超大模型：

```text
训练步数不足，模型还没学充分，反而不如训练一个更合适的小模型。
```

### 100-120 分钟：联系 VLA / WAM

WAM 训练更容易吃算力，因为它可能同时处理：

- 视频序列。
- 语言指令。
- 动作序列。
- 未来状态预测。
- policy 或 value 目标。

所以 baseline 选择要现实：

```text
先跑得通，再谈扩大规模。
```

## 4. 今日输出物

### 4.1 DDP 一步训练

用 2 张 GPU 解释：

```text
1. 
2. 
3. 
4. 
```

### 4.2 Scaling Law 一句话

```text
Scaling Law 的直觉是：
```

### 4.3 小算力选择策略

```text
如果算力有限，我应该：
```

### 4.4 和 baseline 的关系

```text
选择 VLA/WAM baseline 时，我要优先看：
```

## 5. 今日自测

1. DDP 中每张 GPU 的模型参数是否相同？
2. all-reduce 同步的是参数还是梯度？
3. local batch 和 global batch 有什么区别？
4. Scaling Law 主要讨论哪三类资源？
5. 为什么小算力不适合盲目选择最大模型？

## 6. 过关标准

- 能讲出 DDP 的四步流程。
- 能解释 all-reduce 梯度平均。
- 能说明 local/global batch。
- 能用一句话解释 Scaling Law。
- 能把 Scaling Law 和 baseline 选择联系起来。
