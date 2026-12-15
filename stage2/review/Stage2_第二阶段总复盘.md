# Stage 2 第二阶段总复盘

> 范围：Day 1–30  
> 验收结果：9/10，通过  
> 下一步：从阅读与判断进入可运行、可对照的机器人学习实验

## 一页主线

```text
多模态输入
→ 编码为 Tokens
→ Transformer 建立关系
→ 3D VAE 压缩视频
→ DiT 在 Video Latent 中预测未来
→ Causal / Action-Conditioned World Model
→ 从无标签视频发现 Latent Action
→ 对齐真实机器人 Action Space
→ 用 Binning / FAST / Flow / Future State 生成动作
→ 形成 Policy—World Model—Planner 闭环
→ 用固定版本、L1/L2 和消融实验验证 WAM
```

## 最重要的能力边界

```text
视频生成：未来看起来合理
World Model：预测状态怎样变化
Action-Conditioned Simulator：给定动作展开未来
Policy/VLA：根据观察和语言输出动作
Planner：比较候选动作并选择
WAM：把动作与未来后果实质耦合，并用于生成、评估或选择动作
```

## 四维阅读法

任何论文先填写：

```text
(Coupling, Generation, Representation, Usage)
```

再追踪四类证据：

```text
输入输出
→ 条件依赖
→ 训练损失与监督来源
→ 消融、干预和真实执行
```

## 当前实验决策

```text
主 Baseline：Cosmos Policy + LIBERO
执行层级：本机 L0 → 云端 L1 → 小规模 L2
备选：iVideoGPT 64×64 action-conditioned checkpoint
研究扩展：轻量 Policy + Future Feature Head
暂不做：大型模型从头训练、DreamZero 多卡自托管、真实机器人验收
```

## 三个最重要的反例

1. Future Image 很好看，不代表机器人能够实现该未来。
2. Action Head 和 Future Head 同时存在，不代表动作真正利用未来信息。
3. World Model 平均误差不大，不代表 Planner 不会找到并利用它最大的乐观漏洞。

## 下一阶段检查清单

- [ ] 填写云端时间与费用硬上限；
- [ ] 冻结 Cosmos commit、配置、checkpoint 和 Dataset Statistics；
- [ ] 完成环境烟雾测试；
- [ ] 完成 L1-A 与 L1-B；
- [ ] 完成 1 task × 1 seed × 10 episodes；
- [ ] 扩展到 3 seeds × 10 episodes；
- [ ] 保存版本、命令、显存、耗时、输出和失败日志；
- [ ] 只改变 Future Feature Loss，完成 baseline/ablation 对照。

