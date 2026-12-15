# Day 14：CausVid / Self-Forcing

> 今日目标：理解因果流式视频生成为什么重要，以及 exposure bias 为什么会让长时生成崩掉。今天要把 Day 4 的 causal mask 和 Day 9 的视频生成路线连起来。

## 1. 今天要回答的问题

```text
什么是因果视频生成？
为什么机器人控制更需要 causal / streaming？
CausVid 的 teacher-student 直觉是什么？
Self-Forcing 如何缓解 exposure bias？
```

## 2. 今日资料

- CausVid：https://github.com/tianweiy/CausVid
- CausVid 论文：https://arxiv.org/abs/2412.07772
- Self-Forcing：https://github.com/guandeh17/Self-Forcing
- Self-Forcing 论文：https://arxiv.org/abs/2506.08009

## 3. 2 小时安排

### 0-30 分钟：因果视频生成

非因果 / 双向视频生成可能利用完整片段信息：

```text
生成或理解某一帧时，可以间接利用未来帧上下文。
```

因果视频生成要求：

```text
t 时刻只能基于 <= t 的历史生成或预测未来。
```

对机器人来说：

```text
真实控制时未来还没发生，模型不能偷看未来。
```

### 30-65 分钟：CausVid 直觉

CausVid 可以先记成：

```text
高质量双向 diffusion teacher
-> 蒸馏
-> 快速因果自回归 student
```

teacher：

- 质量高。
- 可能较慢。
- 可以利用更强的上下文建模。

student：

- 因果。
- 更快。
- 更适合流式推理。

核心意义：

```text
把离线高质量视频生成能力，压缩到更适合在线预测的因果模型里。
```

### 65-95 分钟：Self-Forcing 与 exposure bias

Exposure bias 完整链路：

```text
训练时条件是真实历史
-> 推理时条件是模型自己生成的历史
-> 输入分布不一致
-> 模型不熟悉自己的错误状态
-> 错误不断累积
```

Self-Forcing 的直觉：

```text
训练时也让模型基于自己生成的历史继续预测。
```

这样模型更早接触自己的错误，并学习如何从不完美历史中继续生成。

### 95-115 分钟：联系 WAM

WAM 需要的不只是“能生成视频”，而是：

- 当前观测来一帧，模型更新一次。
- 动作执行后，新观测回来，模型修正内部预测。
- 系统能在低延迟下持续决策。

所以因果流式和 exposure bias 对机器人非常关键。

### 115-120 分钟：今日收束

写一句：

```text
机器人控制需要因果流式生成，因为真实世界只能按时间向前展开。
```

## 4. 今日输出物

### 4.1 因果视频生成解释

```text
因果视频生成是：
```

### 4.2 CausVid 直觉图

```text
teacher:
student:
蒸馏目标:
```

### 4.3 Exposure bias 因果链

```text
训练：
推理：
问题：
结果：
```

### 4.4 和 WAM 的关系

```text
因果流式生成对 WAM 重要，因为：
```

## 5. 今日自测

1. 因果视频生成和普通离线视频生成有什么不同？
2. CausVid 为什么要 teacher-student？
3. exposure bias 的根因是什么？
4. Self-Forcing 为什么可能缓解 exposure bias？
5. 为什么机器人控制不能只依赖离线完整视频生成？

## 6. 过关标准

- 能解释因果生成。
- 能复述 CausVid 的 teacher-student 路线。
- 能写出 exposure bias 完整因果链。
- 能把 causal / streaming 和机器人闭环控制联系起来。
