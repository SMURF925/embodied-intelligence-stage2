# Stage 2.5：从“聊懂了”到“亲手做过”

继续带练前先读 [`Stage2.5_互动学习指导记忆.md`](Stage2.5_互动学习指导记忆.md)：进入每个新函数先讲透用途、输入输出、完整流程和关联函数，确认理解后才开始写。

新增官方 CS336 Assignment 1 的逐步带练入口：[`Assignment1_带练入口.md`](Assignment1_带练入口.md)。

Stage 2 已经完成概念、公式和论文路线学习。Stage 2.5 不再增加大量论文，而是补齐原始材料中尚未真正动手的部分。

## 为什么需要 Stage 2.5

目前你已经能解释：

- Transformer、视频扩散、latent action 和 WAM 的主线；
- Flow Matching、动作表征与四种 WAM 路线；
- Cosmos Policy / DreamZero / iVideoGPT 等代表方法；
- L0-L3 复现分级和 baseline 选择。

但以下能力仍缺少运行证据：

```text
能否自己写 Attention、Causal Mask、RoPE、KV Cache？
能否训练一个 tiny GPT 并生成文本？
能否实际操作 video latent、spacetime patch 和 diffusion scheduler？
能否让 latent action 在小数据上产生可观察的控制效果？
能否用代码比较 Binning、DCT/FAST 和 Flow？
能否跑通一个真实开源 checkpoint，并留下可复现日志？
```

Stage 2.5 就用代码和实验回答这些问题。

## 原始要求映射

| `stage2/source/第二阶段_任务清单.md` 中的要求 | Stage 2.5 |
|---|---|
| CS336 Assignment 1、从零实现 Transformer / Tokenizer | Day 1-6 |
| 单卡训练小 GPT 并采样 | Day 5 |
| 训练工程：混合精度、裁剪、DDP、Scaling | Day 6 |
| 跑通视频推理，定位 3D VAE、patch、文本条件 | Day 7-9 |
| Genie / LAPA latent action | Day 10-11 |
| 动作表征、WAM 耦合与验证 | Day 12-14 |
| 复现 VLA/WAM baseline | Day 15 |

## 学习规则

Stage 2.5 现在采用“带练”而不是“闭卷补全”。每天约 2 小时：

```text
10 分钟：重写昨天一个核心函数
15 分钟：概念和 shape 预测
25 分钟：当天 API 完整小例子
20 分钟：一两行的模仿练习
35 分钟：主实验，可分级向 AI 求助
15 分钟：测试、排错和实验记录
```

陌生 API 本身就是课程内容，不再假设你已经会。允许查文档、看完整答案；看完后需要解释 shape、做一次单变量修改，并在第二天脱离完整答案重写。

详细方法与每天 API 范围见 [`Stage2.5_带练学习法与API地图.md`](Stage2.5_带练学习法与API地图.md)。在继续 Day 3 前，先完成 [`daily/Day02_5_PyTorch张量操作预备课.md`](daily/Day02_5_PyTorch张量操作预备课.md)。

每一天都必须留下至少三类证据：

1. 代码或配置；
2. 命令输出、测试结果、图像、视频或指标；
3. 自己写的实验结论和失败记录。

只在聊天里回答问题不算完成。测试全绿也不自动算完成，还要解释为什么结果正确。

## 目录

```text
stage2_5/
├── Stage2.5_学习计划_15天.md
├── Stage2.5_带练学习法与API地图.md
├── Stage2.5_学习进度看板.md
├── daily/          每日操作说明
├── labs/           需要亲手完成的代码
├── tests/          自动验收测试
├── review/         每日实验记录
└── artifacts/      图、视频、日志和指标
```

## 双机策略

你有两台可用设备：Apple Silicon Mac 与 Lenovo R9000K 2021 Windows 游戏本。R9000K 可能配备不同型号和显存的 RTX 30 系 GPU，因此不按机器名称猜配置。

暂定安排：

```text
R9000K：CUDA、训练、视频和 checkpoint 推理
Mac：笔记、Git、代码阅读与轻量验证
```

先完成 `daily/Day00_双机设备盘点.md`，再锁定环境。

## 当前入口

所有 Day 0-15 的讲义、代码骨架、自动测试和实验记录模板都已提前生成：

- 总导航：[`Stage2.5_每日入口索引.md`](Stage2.5_每日入口索引.md)
- 总计划：[`Stage2.5_学习计划_15天.md`](Stage2.5_学习计划_15天.md)
- 进度：[`Stage2.5_学习进度看板.md`](Stage2.5_学习进度看板.md)

Day 1-2 与 Day 2.5 已完成。当前返回 [`daily/Day03_课前复习.md`](daily/Day03_课前复习.md) 和 [`daily/Day03_RoPE与KVCache.md`](daily/Day03_RoPE与KVCache.md)。下一次学习开始时，先用 10 分钟脱离完整答案重写 `append_kv_cache`。完成 Day 3 后保留以下内容：

```text
1. warm-up 五个问题
2. RoPE 与 cached forward 代码
3. pytest 和 demo 输出
4. full forward / cached decode 等价性和 cache 增长记录
```

后面的文件“已备好”不代表已经完成。你可以从 H1 提示逐步升级到 H3 完整答案；我会审查的不是“有没有求助”，而是 shape 解释、修改实验、运行证据和隔天重写。
