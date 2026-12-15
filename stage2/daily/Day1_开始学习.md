# Day 1：Stage 2 全局预习

> 今日目标：先建立第二阶段地图，不急着钻细节。今天最重要的是知道“我要去哪”，不是把所有论文都读完。

## 1. 今天要回答的问题

```text
视频生成模型为什么会走向 World Action Model？
World Action Model 和普通视频生成模型的差别在哪里？
第二阶段我最终要选哪个 baseline 来复现？
```

## 2. 今日资料

先看本地文件：

- `stage2/source/第二阶段_任务清单.md`
- `stage2/Stage2_学习计划_30天.md`
- `stage2/Stage2_资料索引.md`

不用今天打开所有链接，只需要扫一遍资料索引，知道有哪些资料。

## 3. 2 小时安排

### 0-20 分钟：扫 Stage 2 总路线

读 `Stage2_学习计划_30天.md` 的这些部分：

- `0. 第二阶段主线`
- `1. 阶段产出`
- `2. 30 天安排`

任务：
- 圈出你最陌生的 5 个词。
causal mask、RoPE、KV cache、BPE、AdamW、混合精度、DDP
- 圈出你最感兴趣的 2 条路线。
一张视频生成路线图
张 WAM 总版图

### 20-50 分钟：读第二阶段任务清单

读 `stage2/source/第二阶段_任务清单.md`。

重点看这些标题：

- CS336 补 Transformer 与训练工程基础。
理解transformer架构，了解训练目标与算力需求的关系
- 视频生成模型论文 / 跑通推理。
理解当前发展路线
- 理解 latent action。
明白 latent action model 是怎么在无动作标签下，从帧间反推出latent动作。
- World Action Model 综述 + π 系列路线。
搞清 WAM 有哪几条技术路线、VLA/π 系列如何演进
- 复现一个 VLA/WAM baseline。
对wam的更深刻理解
任务：
- 每个标题下面写一句“这一块为什么重要”。

### 50-80 分钟：整理第二阶段知识地图

把下面链路补完整：

```text
Transformer/训练工程
  -> 视频生成模型
  -> latent action model
  -> wam 
  -> baseline 复现
```

参考答案方向：

```text
Transformer/训练工程
  -> 视频生成模型
  -> latent action
  -> WAM 技术路线
  -> π 系列 / VLA action head
  -> baseline 复现
```

### 80-105 分钟：初选 baseline

先不要深入，只做第一印象判断。

候选：

- OpenVLA
- iVideoGPT
- Vid2World
- Cosmos Policy
- DreamZero
- Fast-WAM / LingBot-VA
- openpi / π0-FAST

填表：

| baseline | 第一印象 | 我为什么感兴趣 | 我担心什么 |
|---|---|---|---|
| OpenVLA |  |  |  |
| iVideoGPT |  |  |  |
| Vid2World |  |  |  |
| Cosmos Policy |  |  |  |
| DreamZero |  |  |  |
| Fast-WAM / LingBot-VA |  |  |  |
| openpi / π0-FAST |  |  |  |
## 80-105 分钟：初选 baseline

我目前还不了解这些 baseline，暂时不做选择。

### 我现在知道的最低限度

- OpenVLA：应该和 VLA 有关，可能是直接从视觉和语言输出机器人动作。
- iVideoGPT：名字里有 VideoGPT，可能和视频 token / 自回归世界模型有关。
- Vid2World：名字暗示从视频到世界模型。
- Cosmos Policy：可能是 Cosmos 视频/世界模型接到机器人 policy。
- DreamZero：可能是 WAM 直接作为 zero-shot policy。
- Fast-WAM / LingBot-VA：目前完全不了解。
- openpi / π0-FAST：可能和 π 系列机器人模型、动作 tokenizer 有关。

### 我的真实状态

这些名字我现在都只是听过或第一次见，还不能判断优劣。


### 105-120 分钟：今日输出

写 10 句话：

```text
1. 第二阶段的主线是：全面理解transformer，wam，vla，latent action
2. Transformer 基础重要，因为：transformer是vla wam 的主要架构，是基础
3. 视频生成重要，因为：wam 和视频生成都要求生成预测对未来的环境状态
4. latent action 重要，因为： latent action 是从帧间反推动作，是基础
5. WAM 和普通 world model 的区别是： 不清楚
6. WAM 和 VLA 的关系是：vla是wam 的前导，
7. π 系列值得看，因为：这个系列引领了wam的发展路线
8. 我现在最想复现的是：不知道
9. 我最担心的困难是：理解困难
10. 明天我要先补：transformer
```

## 4. 今日自测

不用查资料，尝试回答：

1. 普通视频生成模型为什么不能直接当机器人 policy？
应该视频没法生成机器人可执行动作
2. latent action 想解决什么问题？
解决动作序列标注，如何让机器人理解动作的问题
3. WAM 的核心是不是“生成未来视频”？如果不是，还缺什么？
不是，是理解未来环境状态，生成动作指令，并理解动作给环境带来的影响
4. 为什么第二阶段先补 Transformer 和训练工程？
因为transformer是wam vla 的基础架构，很重要
## 5. 我会怎么看你的 Day 1 笔记

我会重点看：

- 你有没有抓住“视频生成 -> 动作 -> 闭环控制”这条主线。
- 你有没有把 WAM 和普通视频生成区分开。
- baseline 初选是否有理由，而不是只看名字。
- 有没有哪些概念只是抄了词，但还没有自己的解释。
