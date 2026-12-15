# Stage 2 资料索引

这个文件把第二阶段 PDF 里的资料链接集中整理，之后学习时直接从这里进入。

## 1. 基础课程：Transformer 与训练工程

- CS336 主页：https://cs336.stanford.edu/
- CS336 作业组织：https://github.com/stanford-cs336
- 中文导读：https://zhuanlan.zhihu.com/p/1920481840084550142
- 视频关键词：`Stanford CS336 Language Modeling from Scratch Spring 2025`
- B 站搜索关键词：`CS336 从零开始搓大模型`

重点看：
- Lecture 1-5：Transformer、attention、tokenizer、训练基础。
- Lecture 6-9：systems、DDP、mixed precision、Scaling Law。

## 2. 视频生成

- Sora 技术报告解读：https://zhuanlan.zhihu.com/p/706722494
- CogVideoX：https://github.com/THUDM/CogVideo
- CogVideoX 论文：https://arxiv.org/abs/2408.06072
- Open-Sora：https://github.com/hpcaitech/Open-Sora
- Open-Sora 代码解读：https://zhuanlan.zhihu.com/p/681630040
- CausVid：https://github.com/tianweiy/CausVid
- CausVid 论文：https://arxiv.org/abs/2412.07772
- Self-Forcing：https://github.com/guandeh17/Self-Forcing
- Cosmos：https://arxiv.org/abs/2501.03575
- Cosmos 代码：https://github.com/NVIDIA/Cosmos

代码重点：
- Open-Sora：`opensora/models/vae`
- Open-Sora：`opensora/models/dit`

## 3. Latent Action

- Genie 论文：https://arxiv.org/abs/2402.15391
- Genie 精读：https://zhuanlan.zhihu.com/p/686215795
- LAPA 论文：https://arxiv.org/abs/2410.11758
- LAPA 项目页：https://latentactionpretraining.github.io/
- LAPA 代码：https://github.com/LatentActionPretraining/LAPA
- LAPA 精读：https://zhuanlan.zhihu.com/p/6982550143

关键问题：
- latent action 是什么？
- 为什么它可以从无动作标签视频中学习？
- 它和真实机器人动作之间靠什么对齐？

## 4. WAM / Robot World Model 综述

- World Action Models: The Next Frontier in Embodied AI：https://arxiv.org/abs/2605.12090
- Awesome-WAM：https://github.com/OpenMOSS/Awesome-WAM
- Robot World Model Survey：https://ntumars.github.io/wm-robot-survey/
- WAM 路线梳理：https://song2yu.github.io/world-model-vla/world-action-model.html
- 小红书路线笔记：https://www.xiaohongshu.com/explore/69a6ed98000000001a02700f

阅读目标：
- WAM 定义。
- WAM 和 VLA / world model / simulator / policy 的关系。
- Cascaded、Joint、AR、World-Model-Augmented 四条路线。

## 5. WAM 核心论文和代码

- UniSim：https://arxiv.org/abs/2310.06114
- Cosmos Policy：https://arxiv.org/abs/2601.16163
- Cosmos Policy 代码：https://github.com/NVlabs/cosmos-policy
- DreamZero：https://arxiv.org/abs/2602.15922
- DreamZero 代码：https://github.com/dreamzero0/dreamzero
- iVideoGPT：https://arxiv.org/abs/2405.15223
- iVideoGPT 代码：https://github.com/thuml/iVideoGPT
- iVideoGPT 项目页：https://thuml.github.io/iVideoGPT/
- WorldVLA：https://arxiv.org/abs/2506.21539
- Vid2World：https://arxiv.org/abs/2505.14357
- Vid2World 代码：https://github.com/thuml/Vid2World

第二阶段重点路线：
- Joint Video-Action Diffusion：DreamZero / Cosmos Policy。
- Baseline 候选：LingBot-VA / Fast-WAM / Vid2World / iVideoGPT / OpenVLA。

## 6. π 系列 / VLA 动作表征

- Physical Intelligence 官网：https://www.pi.website/
- π0 论文：https://arxiv.org/abs/2410.24164
- openpi：https://github.com/Physical-Intelligence/openpi
- FAST：https://www.pi.website/research/fast
- π0.5 官网文章：https://www.pi.website/
- π*0.6：https://arxiv.org/abs/2511.14759
- π0.7：https://arxiv.org/abs/2604.15483
- OpenVLA：https://openvla.github.io/
- OpenVLA 代码：https://github.com/openvla/openvla
- GR-2：https://arxiv.org/abs/2410.06158
- GR-2 项目页：https://gr2-manipulation.github.io/
- π0-FAST 中文拆解：https://blog.csdn.net/v_JULY_v/article/details/145475733

动作表征对比：
- 离散 action token：OpenVLA。
- FAST tokenizer：π0-FAST。
- flow matching 连续动作：π0。
- latent-frame action：Cosmos Policy。

## 7. 评测基准

- LIBERO：https://github.com/Lifelong-Robot-Learning/LIBERO
- SimplerEnv：https://github.com/simpler-env/SimplerEnv
- RoboCasa：https://robocasa.ai/

选择 baseline 时重点看：
- 是否能本地跑通。
- 是否需要机器人数据。
- 是否需要大 GPU。
- 是否能对应 WAM 主线问题。
- 是否有清晰评测指标。
