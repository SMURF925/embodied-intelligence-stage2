# Stage 2 学习进度看板

> 用法：每天学完后，把状态从 `未开始` 改成 `已完成`，并填一句“今天最重要的一句话”。

## 总进度

| 模块 | 天数 | 状态 | 最终产出 |
|---|---:|---|---|
| Transformer 与训练工程 | Day 1-8 | 已完成 | Transformer 训练工程概念图 |
| 视频生成 | Day 9-15 | 已完成 | 视频生成到 WAM 桥接图 |
| Latent Action | Day 16-19 | 已完成 | Genie/LAPA 数据流图 |
| WAM 综述与路线 | Day 20-22 | 已完成 | WAM 总版图 |
| π 系列与动作表征 | Day 23-25 | 已完成 | π 系列时间线 |
| Baseline 决策 | Day 26-30 | 已完成（Day 29 综合自测未答） | 复现路线选择表与小规模 L2 证据 |

## 每日记录

| Day | 主题 | 状态 | 今天最重要的一句话 |
|---:|---|---|---|
| 1 | Stage 2 全局预习 | 已完成 | 视频生成要走向 WAM，因为 WAM 不只预测未来状态，还要理解动作如何改变未来。 |
| 2 | CS336 Transformer 总览 | 已完成 | Transformer block 用 Attention 交换 token 信息，用 MLP 逐 token 加工，并靠 Residual 与 LayerNorm 稳定深层训练。 |
| 3 | Multi-Head Attention | 已完成 | Q/K 决定关注权重，V 提供被汇总内容，multi-head 用不同子空间学习多种关系。 |
| 4 | Causal Mask 与 KV Cache | 已完成 | Causal mask 保证因果可见性，KV cache 用历史 K/V 复用降低生成延迟。 |
| 5 | RoPE / 位置编码 | 已完成 | RoPE 通过旋转 Q/K，让 attention 分数感知相对位置差。 |
| 6 | BPE Tokenizer | 已完成 | Tokenizer 输出 token IDs，BPE 合并最高频相邻符号对，action tokenizer 会影响控制精度。 |
| 7 | AdamW / 混合精度 / 梯度裁剪 | 已完成 | 训练工程不改模型结构，但决定大规模 VLA/WAM 能否稳定高效训练。 |
| 8 | DDP 与 Scaling Law | 已完成 | DDP 同步梯度，Scaling Law 强调参数、数据和算力匹配。 |
| 9 | 视频生成总路线 | 已完成 | 视频生成提供未来视觉预测，但 WAM 还需要动作条件、规划和闭环。 |
| 10 | DiT 到视频 DiT | 已完成 | 3D VAE 压缩时空，spacetime patch 把视频 latent 变成 Transformer tokens。 |
| 11 | Sora / Cosmos 思想 | 已完成 | Spacetime patches 与 scaling 提供世界预测基础，但 WAM 仍需动作、规划和闭环接口。 |
| 12 | Open-Sora / CogVideoX 代码结构 | 已完成 | VAE 把 pixels 变成 latent，patch embedding 把 latent 变成 tokens，条件在 DiT 中融合。 |
| 13 | 跑通一个视频生成推理 | 已完成 | Transformer 预测去噪目标，Scheduler 按公式更新 latent，VAE 最后解码。 |
| 14 | CausVid / Self-Forcing | 已完成 | CausVid 改善因果流式速度，Self-Forcing 缩小训练与自回归推理的分布差异。 |
| 15 | 视频生成小结 | 已完成 | 视频生成是 WAM 的预测底座，但完整系统还需动作对齐、评价、规划和真实闭环。 |
| 16 | Genie 论文 | 已完成 | Video token 描述画面，latent action 描述变化，Dynamics Model 根据历史和动作预测未来。 |
| 17 | Genie latent action 直觉 | 已完成 | 可重建、可控、可解释、可执行是四种不同能力，必须通过干预与闭环逐层验证。 |
| 18 | LAPA | 已完成 | LAPA 用下一帧提取 latent 伪标签，用当前观察和语言预测 latent，最终以真实动作监督微调。 |
| 19 | Latent action 小结 | 已完成 | Inverse model、latent policy 和真实动作 policy 的条件与监督不同，不能含混地称为预测动作。 |
| 20 | WAM 综述 1 | 已完成 | WAM 的核心是动作与未来状态的实质耦合，而不是简单增加视频和动作两个输出头。 |
| 21 | WAM 综述 2 | 已完成 | 用 Coupling、Generation、Representation、Usage 四个独立坐标分析 WAM，证据不足时保留未知项。 |
| 22 | 四条 WAM 路线对比 | 已完成 | 路线选择要同时比较误差链、延迟、数据、代码和算力，并先做符合硬约束的最小实验。 |
| 23 | π0 与 action head | 已完成 | Flow Matching 用真实动作构造速度监督，推理时从噪声积分得到连续 action chunk。 |
| 24 | π 系列时间线 | 已完成 | π 系列沿连续控制、动作压缩、开放泛化、经验改进、策略引导逐步演进。 |
| 25 | OpenVLA / GR-2 动作表征 | 已完成 | WAM 常用未来 latent 表示世界、用 Flow/cVAE/FAST 表示动作，并依靠真实观察闭环纠偏。 |
| 26 | Cosmos Policy / DreamZero | 已完成 | 已比较两条路线，学习笔记评价为基本过关。 |
| 27 | iVideoGPT / Vid2World / WorldVLA | 已完成 | 已按 Coupling、Generation、Representation、Usage 区分路线。 |
| 28 | baseline 复现决策 | 已完成 | 主选 Cosmos Policy + LIBERO，备选 iVideoGPT；先做 L1 再做 L2。 |
| 29 | 复现计划 | 已完成（最终综合自测未答） | 已写执行计划和验收标准；不把未答自测误记为未学习。 |
| 30 | 第二阶段总复盘 | 已完成 | 已完成总复盘和研究判断；后续云端取得两任务各 10/10 的小规模 L2 结果。 |

## 阶段自测

每 5 天做一次：

```text
1. 我能不能画出这 5 天的主线图？
2. 我能不能用 3 分钟讲给别人听？
3. 我能不能说出它和 WAM / VLA 的关系？
4. 哪个概念我还只是“看懂了”，但不能复述？
```
