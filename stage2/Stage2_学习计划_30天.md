# Stage 2 学习计划：从视频生成到 World Action Model

> 建议节奏：每天 2 小时。先抓概念直觉，再补公式和代码细节。遇到公式时，必须写出每一步含义，不只抄结论。

## 0. 第二阶段主线

Stage 2 的目标不是“泛泛读很多论文”，而是回答一个更接近研究和复现的问题：

```text
视频生成模型怎样变成 World Action Model？
如果我要复现一个可落地的 VLA/WAM baseline，我应该选哪条路线？
```

核心链路：

```text
Transformer/训练工程
  -> 视频生成模型
  -> 3D VAE / spacetime patch / cross-attention
  -> latent action
  -> WAM 技术路线
  -> π 系列 / VLA action head
  -> baseline 复现选择
```

## 1. 阶段产出

学完第二阶段，你应该拥有这些东西：

- 一张 Transformer 训练工程概念图：attention、causal mask、RoPE、KV cache、BPE、AdamW、混合精度、DDP、Scaling Law。
- 一张视频生成路线图：DDPM -> DiT -> Sora -> CogVideoX/Open-Sora -> CausVid/Self-Forcing。
- 一张 Genie/LAPA latent action 数据流图。
- 一张 WAM 总版图：Cascaded、Joint Video-Action Diffusion、Autoregressive Action World Model、World-Model-Augmented VLA。
- 一张 π 系列技术时间线：π0 -> π0-FAST -> π0.5 -> π*0.6 -> π0.7。
- 一个 baseline 复现决策表：OpenVLA、iVideoGPT、Vid2World、Cosmos Policy、DreamZero、Fast-WAM/LingBot-VA。

## 2. 30 天安排

### Day 1：Stage 2 全局预习

目标：
- 读完 `stage2/source/第二阶段_任务清单.md`。
- 写出你自己的第二阶段主线：基础工程、视频生成、latent action、WAM、baseline。

输出：
- 用 10 句话解释“为什么 WAM 是视频生成和机器人 policy 的交叉点”。
- 列出你最想复现的 2 个 baseline 候选。

### Day 2：CS336 Lecture 1 - Transformer 总览

资料：
- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336

目标：
- 理解 Transformer block 的输入输出。
- 分清 attention、MLP、residual、layer norm 的作用。

输出：
- 画一个 Transformer block 数据流图。
- 用自己的话解释：为什么 attention 能让 token 互相“看见”？

### Day 3：Multi-Head Attention

目标：
- 写清 Q、K、V 的来源。
- 理解 scaled dot-product attention。

公式拆解：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

逐步理解：
- `QK^T`：每个 query 和每个 key 做相似度打分。
- `/ sqrt(d_k)`：防止维度大时点积过大，softmax 变得过尖。
- `softmax(...)`：把相似度变成权重。
- `... V`：用权重对 value 加权求和，得到上下文表示。

输出：
- 手写一个 3-token 的 attention 小例子，哪怕只写矩阵尺寸也可以。
- 解释 multi-head 为什么不是“重复算几遍”，而是让模型从多个子空间看关系。

### Day 4：Causal Mask 与 KV Cache

目标：
- 理解 causal mask 为什么阻止模型偷看未来 token。
- 理解 KV cache 为什么能加速自回归生成。

输出：
- 画一个 5-token causal mask 矩阵。
- 写出 prefill 和 decode 两个阶段 KV cache 的区别。

### Day 5：RoPE / 位置编码

目标：
- 知道为什么纯 attention 本身没有顺序感。
- 理解 RoPE 是把位置信息编码进 Q/K 的旋转关系里。

输出：
- 用一句话解释 absolute position embedding、relative position bias、RoPE 的差别。
- 写出 RoPE 的直觉：位置差会影响 Q 和 K 的相似度。

### Day 6：BPE Tokenizer

目标：
- 讲清 BPE 怎么从字符合并成 token。
- 理解 encode/decode 和词表大小的关系。

输出：
- 用一个小语料手算 3 次 BPE merge。
- 解释 tokenizer 为什么会影响模型训练效率和泛化。

### Day 7：AdamW、梯度裁剪、混合精度

目标：
- 分清 Adam 和 AdamW。
- 知道 fp16/bf16 为什么省显存，loss scaling 为什么必要。
- 知道 gradient clipping 防止什么问题。

公式拆解：

```text
w <- w - lr * update - lr * weight_decay * w
```

逐步理解：
- `w`：当前参数。
- `lr * update`：根据梯度方向更新参数。
- `lr * weight_decay * w`：把参数往 0 拉，降低过拟合和参数爆大风险。
- AdamW 的重点：weight decay 和梯度更新解耦。

输出：
- 写一个“三件套表格”：AdamW / mixed precision / gradient clipping 分别解决什么问题。

### Day 8：DDP 与 Scaling Law

目标：
- 理解 DDP 的 all-reduce：每张卡算局部梯度，再同步平均梯度。
- 理解 Scaling Law 的直觉：参数、数据、算力要匹配。

输出：
- 用 2 张 GPU 的例子解释 DDP 一步训练发生了什么。
- 回答：为什么小算力不一定适合硬训超大模型？

### Day 9：视频生成总路线

资料：
- CogVideoX：https://github.com/THUDM/CogVideo
- Open-Sora：https://github.com/hpcaitech/Open-Sora
- CausVid：https://github.com/tianweiy/CausVid
- Self-Forcing：https://github.com/guandeh17/Self-Forcing

目标：
- 建立 DDPM -> DiT -> Sora -> CogVideoX/Open-Sora -> CausVid/Self-Forcing 的路线。

输出：
- 写一张路线表：每个模型解决了前一代的什么问题。

### Day 10：DiT 到视频 DiT

目标：
- 理解 image patch 和 spacetime patch 的区别。
- 理解为什么视频模型需要处理时间维。

输出：
- 画出图片 DiT 和视频 DiT 的输入 token 差别。
- 解释 3D VAE 为什么能降低视频生成成本。

### Day 11：Sora / Cosmos 技术报告思想

资料：
- Sora 解读：https://zhuanlan.zhihu.com/p/706722494
- Cosmos：https://arxiv.org/abs/2501.03575
- Cosmos 代码：https://github.com/NVIDIA/Cosmos

目标：
- 理解 scaling + spacetime patch 的范式。
- 理解 world foundation model 为什么对 Physical AI 有意义。

输出：
- 写 5 条“视频生成模型变成世界模型还缺什么”。

### Day 12：Open-Sora / CogVideoX 代码结构

资料：
- Open-Sora：https://github.com/hpcaitech/Open-Sora
- CogVideoX：https://github.com/THUDM/CogVideo
- Open-Sora 代码解读：https://zhuanlan.zhihu.com/p/681630040

目标：
- 看懂 3D VAE、DiT backbone、text cross-attention 三个位置。

输出：
- 在笔记里写：视频输入如何变成 latent，latent 如何变成 token，文本条件如何注入。

### Day 13：跑通一个视频生成推理

目标：
- 优先选 CogVideoX diffusers 版或 Open-Sora 的轻量推理路径。
- 如果本机环境不够，就只读 demo pipeline 和推理代码。

输出：
- 记录模型加载、prompt 输入、latent 生成、decode 输出的流程。
- 标出最可能改造成 action conditioning 的位置。

### Day 14：CausVid / Self-Forcing

资料：
- CausVid：https://github.com/tianweiy/CausVid
- Self-Forcing：https://github.com/guandeh17/Self-Forcing

目标：
- 理解因果流式视频生成和 exposure bias。

输出：
- 回答：为什么机器人控制更偏好因果/流式生成，而不只是离线生成完整视频？

### Day 15：视频生成小结

目标：
- 把 Day 9-14 串起来。

输出：
- 一张视频生成到 WAM 的桥接图。
- 写出：视频模型要成为 WAM，至少需要动作条件、因果性、可交互性、policy 接口。

### Day 16：Genie 论文

资料：
- Genie：https://arxiv.org/abs/2402.15391
- Genie 精读：https://zhuanlan.zhihu.com/p/686215795

目标：
- 理解从无动作标签视频里学 latent action。

输出：
- 画 Genie 数据流：相邻帧 -> latent action model -> 离散动作 -> dynamics -> 下一帧。

### Day 17：Genie 的 latent action 直觉

目标：
- 理解“动作不是人工标注的控制量，而是模型为解释帧变化学出来的隐变量”。

输出：
- 写 3 个例子：同一状态下，不同 latent action 可能导致哪些不同下一帧。

### Day 18：LAPA

资料：
- LAPA 论文：https://arxiv.org/abs/2410.11758
- LAPA 项目页：https://latentactionpretraining.github.io/
- LAPA 代码：https://github.com/LatentActionPretraining/LAPA
- LAPA 精读：https://zhuanlan.zhihu.com/p/6982550143

目标：
- 理解 latent action 如何迁移到机器人 VLA。

输出：
- 回答：latent action 和真实机器人动作之间靠什么对齐？

### Day 19：latent action 小结

目标：
- 对比 Genie 和 LAPA。

输出：
- 表格：训练数据、是否有动作标签、latent action 形式、如何用于控制、局限。

### Day 20：WAM 综述 1

资料：
- World Action Models: The Next Frontier in Embodied AI：https://arxiv.org/abs/2605.12090
- Awesome-WAM：https://github.com/OpenMOSS/Awesome-WAM

目标：
- 建立 WAM 总定义和问题版图。

输出：
- 写出 WAM、World Model、VLA、Policy、Simulator 的区别。

### Day 21：WAM 综述 2

资料：
- Robot World Model Survey：https://ntumars.github.io/wm-robot-survey/
- WAM 路线梳理：https://song2yu.github.io/world-model-vla/world-action-model.html

目标：
- 形成技术路线分类。

输出：
- 画 WAM 总版图：Cascaded、Joint、AR、World-Model-Augmented。

### Day 22：四条 WAM 路线对比

目标：
- 对比路线 A/B/C/D 的优点和坑。

输出：
- 表格：核心思想、代表工作、优点、主要坑、适合复现程度。

### Day 23：π0 与 action head

资料：
- π0：https://arxiv.org/abs/2410.24164
- openpi：https://github.com/Physical-Intelligence/openpi
- FAST：https://www.pi.website/research/fast

目标：
- 理解 VLA 三段式：Vision Encoder -> LLM Backbone -> Action Head。
- 对比 flow matching 连续动作和 action tokenizer。

输出：
- 写：为什么动作 head 是 VLA 的关键设计点？

### Day 24：π 系列时间线

资料：
- π0.5 官网：https://www.pi.website/
- π*0.6：https://arxiv.org/abs/2511.14759
- π0.7：https://arxiv.org/abs/2604.15483

目标：
- 理解 π0 -> π0-FAST -> π0.5 -> π*0.6 -> π0.7 的能力演进。

输出：
- 时间线表格：新增能力 / 新增数据 / 新增训练目标 / 和 WAM 的关系。

### Day 25：OpenVLA / GR-2 动作表征

资料：
- OpenVLA：https://openvla.github.io/
- OpenVLA 代码：https://github.com/openvla/openvla
- GR-2：https://arxiv.org/abs/2410.06158
- GR-2 项目页：https://gr2-manipulation.github.io/

目标：
- 对比离散 action token、FAST tokenizer、flow matching、latent-frame action。

输出：
- 回答：WAM 更适合哪种动作表征？为什么？

### Day 26：Cosmos Policy / DreamZero

资料：
- Cosmos Policy：https://arxiv.org/abs/2601.16163
- Cosmos Policy 代码：https://github.com/NVlabs/cosmos-policy
- DreamZero：https://arxiv.org/abs/2602.15922
- DreamZero 代码：https://github.com/dreamzero0/dreamzero

目标：
- 理解 Joint Video-Action Diffusion 思路。

输出：
- 表格：问题、核心方法、动作如何表示、未来状态如何表示、是否能做 policy、复现难度。

### Day 27：iVideoGPT / Vid2World / WorldVLA

资料：
- iVideoGPT：https://arxiv.org/abs/2405.15223
- iVideoGPT 代码：https://github.com/thuml/iVideoGPT
- iVideoGPT 项目页：https://thuml.github.io/iVideoGPT/
- Vid2World：https://arxiv.org/abs/2505.14357
- Vid2World 代码：https://github.com/thuml/Vid2World
- WorldVLA：https://arxiv.org/abs/2506.21539

目标：
- 理解 AR/action world model 路线。

输出：
- 比较 AR 路线和 Diffusion 路线在动作精度、推理延迟、scaling 上的差别。

### Day 28：baseline 复现决策

资料：
- LIBERO：https://github.com/Lifelong-Robot-Learning/LIBERO
- SimplerEnv：https://github.com/simpler-env/SimplerEnv
- RoboCasa：https://robocasa.ai/

目标：
- 选出一个主 baseline 和一个备选 baseline。

建议优先级：
- 如果重视本地跑通：OpenVLA / iVideoGPT / Vid2World。
- 如果重视 WAM 主线：Cosmos Policy / DreamZero / Fast-WAM / LingBot-VA。
- 如果重视动作表征：openpi / π0-FAST。

输出：
- baseline 选择表：环境要求、算力要求、数据要求、代码成熟度、和 WAM 主线相关度。

### Day 29：复现计划

目标：
- 把 Day 28 的 baseline 变成可执行复现计划。

输出：
- 写清楚：环境、数据、模型、训练/推理命令、预期结果、最小成功标准。

### Day 30：第二阶段总复盘

目标：
- 形成自己的研究判断。

输出：
- 1000 字以内回答：

```text
如果让我搭一个能复现的 WAM，我会选哪条路线？
为什么不选其他路线？
我能先复现哪一部分？
下一阶段要补什么？
```

## 3. 第二阶段背诵主线

1. Transformer 提供 token 建模和 scaling 基础。
2. 视频生成把图像生成扩展到时空 token。
3. 3D VAE 负责压缩视频，spacetime patch 负责把视频变成 Transformer 可处理的序列。
4. 纯视频生成还不是 WAM，因为它缺少动作接口和闭环控制。
5. latent action 试图从无动作标签视频中反推出可控动作表示。
6. Genie 证明可以从视频帧变化中学习离散 latent action。
7. LAPA 把 latent action 接到机器人 VLA，用少量动作标签完成对齐。
8. WAM 的关键是同时理解未来状态和可执行动作。
9. Cascaded WAM 直观但容易误差叠加。
10. Joint Video-Action Diffusion 更贴近 WAM 定义，但训练和推理成本高。
11. AR Action World Model 容易 scaling，但动作 tokenizer 很难。
12. World-Model-Augmented VLA 更现实，适合把 world model 当规划器、评估器或训练辅助。
13. π0 用 flow matching 生成连续动作。
14. FAST 把动作高效 token 化。
15. π0.7 的 subgoal image 和策略上下文让 policy 更像 world-model-aware policy。

## 4. 学习时的判断标准

每天学完只看三个问题：

```text
1. 我能不能用自己的话解释今天的核心概念？
2. 我能不能画出今天的方法数据流？
3. 我能不能说出它和 WAM / VLA 的关系？
```

如果三个问题都能答出来，这一天就算过关。
