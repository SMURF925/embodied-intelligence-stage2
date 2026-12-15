# Day 15：视频生成小结

> 今日目标：把 Day 9-14 串成一张“视频生成到 WAM”的桥接图。今天不学新模型，主要做整理、复盘和路线判断。

## 1. 今天要回答的问题

```text
视频生成已经提供了什么能力？
视频生成距离 WAM 还缺什么？
如果我要把视频 DiT 改成 WAM，第一步应该改哪里？
下一阶段 latent action 为什么重要？
```

## 2. 今日资料

复习本地文件：

- `stage2/review/Day9_学习笔记.md`
- `stage2/review/Day10_学习笔记.md`
- `stage2/daily/Day11_开始学习.md`
- `stage2/daily/Day12_开始学习.md`
- `stage2/daily/Day13_开始学习.md`
- `stage2/daily/Day14_开始学习.md`

## 3. 2 小时安排

### 0-30 分钟：复盘视频生成路线

默写：

```text
DDPM
-> DiT
-> Sora / Cosmos
-> CogVideoX / Open-Sora
-> CausVid / Self-Forcing
```

每个节点写一句：

- 它解决了什么？
- 它留下了什么问题？

### 30-60 分钟：视频生成提供了什么能力

视频生成模型提供：

- 未来视觉状态预测。
- 时空一致性建模。
- 文本到视频条件生成。
- latent video 表示。
- diffusion / DiT 生成框架。

这些是 WAM 的基础，但还不是完整 WAM。

### 60-95 分钟：视频生成到 WAM 的缺口

至少写出 6 个缺口：

```text
1. action condition
2. action space alignment
3. causal streaming
4. closed-loop correction
5. planning / value / policy interface
6. real robot data and evaluation
```

每个缺口写一句解释。

### 95-115 分钟：你自己的改造方案

假设你有一个 Video DiT：

```text
input: current observation video + text instruction
output: future video
```

你要把它改成 WAM：

```text
input: current observation + text instruction + candidate action
output: action-conditioned future + optional score
```

请决定：

- action 是全局 embedding、action tokens，还是时间对齐 embedding？
- 输出只是视频，还是加 value / success score？
- 推理是离线整段，还是因果流式？

### 115-120 分钟：今日收束

写一句：

```text
视频生成是 WAM 的世界预测底座，latent action 是把无动作视频接入控制学习的关键桥。
```

## 4. 今日输出物

### 4.1 视频生成到 WAM 桥接图

```text
Video generation
-> 
-> 
-> 
-> World Action Model
```

### 4.2 六个缺口

| 缺口 | 为什么重要 |
|---|---|
| action condition |  |
| action space alignment |  |
| causal streaming |  |
| closed-loop correction |  |
| planning / value / policy interface |  |
| real robot data and evaluation |  |

### 4.3 我的 WAM 改造方案

```text
我会选择的 action 注入方式：
原因：
输出：
最大风险：
```

### 4.4 100 字总结

```text
视频生成模型要成为 WAM，必须：
```

## 5. 今日自测

1. 视频生成和 WAM 最大区别是什么？
2. 3D VAE 和 spacetime patch 在桥接图里分别负责什么？
3. action conditioning 为什么不能只靠 prompt 描述？
4. causal streaming 为什么重要？
5. 为什么下一阶段要学 latent action？

## 6. 过关标准

- 能画出视频生成到 WAM 的桥接图。
- 能列出至少 6 个缺口。
- 能提出一个初步 WAM 改造方案。
- 能说明 latent action 在下一阶段的价值。
