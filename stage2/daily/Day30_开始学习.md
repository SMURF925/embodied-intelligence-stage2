# Day 30：第二阶段总复盘与研究判断

> 今日目标：把 30 天知识压缩成一条可解释、可复现、可继续研究的主线，并完成第二阶段验收。

## 1. 先闭卷画完整主线

```text
Transformer 与训练工程
-> 视频生成：pixel/video latent/spacetime tokens
-> causal/action-conditioned world prediction
-> latent action：从状态变化提取控制因素
-> WAM：动作与未来状态实质耦合
-> action representation：Binning / FAST / Flow / Future State
-> Policy / Simulator / Planning / Augmentation
-> baseline 选择与可执行复现
```

每个箭头都要补一句“为什么需要下一步”，不能只写名词。

## 2. 五张核心图

闭卷画完，再对照此前笔记修正：

1. Transformer block 与 Attention 数据流。
2. 视频输入经 3D VAE、spacetime patch、DiT、Scheduler、VAE decode 的流程。
3. Genie/LAPA 的 latent action 监督变化。
4. WAM 的四维坐标与四条路线。
5. π 系列时间线与四种动作表征。

## 3. 第二阶段必须会写的公式

### Attention

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

### AR 分解

\[
p(y_{1:N}\mid x)=\prod_{i=1}^{N}p(y_i\mid x,y_{<i})
\]

### WAM 转移

\[
p(s_{t+1}\mid s_t,a_t)
\]

### Flow Matching

\[
A^\tau=\tau A+(1-\tau)\epsilon,qquad
u=A-\epsilon
\]

### 联合训练

\[
\mathcal L=\lambda_s\mathcal L_{state}+\lambda_a\mathcal L_{action}
\]

### Advantage

\[
A(s,a)=Q(s,a)-V(s)
\]

要求：不仅写公式，还要逐个解释变量、训练时谁是已知答案、推理时谁不可用。

## 4. 研究判断：1000 字以内

按以下结构写，不要照抄课程答案：

```text
1. 我认为可复现 WAM 的最小定义是什么？
2. 我会选择哪条路线和哪个 baseline？
3. 为什么这个选择符合我的硬件、数据和学习目标？
4. 为什么暂时不选 Cascaded、DreamZero 或纯 AR Action WM？
5. 我能先复现到 L0/L1/L2/L3 中哪一级？
6. 最小成功标准是什么？
7. 下一阶段最需要补的工程或数学能力是什么？
```

## 5. 当前推荐结论不是标准答案

```text
路线：先做可评测的 Joint WAM checkpoint 推理，再做轻量 WM-Augmented VLA 扩展。
主 baseline：Cosmos Policy + LIBERO，先 L1 再 L2。
备选：iVideoGPT 小模型推理，验证 AR interactive world model。
后续研究扩展：OpenVLA/轻量 Policy + Future Feature Head。
暂不做：DreamZero 14B 多卡完整复现和大型 WAM 从头训练。
```

你可以不同意，但必须用硬件、数据、代码、指标和研究问题给出替代证据。

## 6. 终测题

### 概念

1. WAM、World Model、VLA、Policy、Simulator 有何区别？
2. 为什么 Joint、AR、Flow、Latent、Policy 可以同时描述一个模型？
3. 为什么“有 future head”不等于动作真正受未来约束？

### 数学

4. 手算一个 3-token Attention 的矩阵尺寸。
5. 从 Flow 插值逐步求导目标速度，并写一次 Euler 更新。
6. 给定 `Q=0.8,V=0.55`，计算 Advantage 并解释策略倾向。

### 工程

7. VAE、DiT、Scheduler、Action Head 各自在哪里？
8. 混合精度、梯度裁剪、DDP 分别解决什么？
9. 如何证明一次 baseline 评测可重复？

### 研究判断

10. 若未来图像很准但动作成功率低，你先检查哪三类问题？
11. 若 Planner 总选现实中失败的动作，可能是什么问题？
12. 只有一张小 GPU 时，你怎样缩小实验而仍保留有效结论？

## 7. 评分表

| 维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 主线 | 只能列名词 | 能说流程 | 能解释每个箭头的因果 |
| 数学 | 不能复现 | 能抄公式 | 能推导、手算、解释变量 |
| 方法阅读 | 按标题分类 | 能找输入输出 | 能找条件依赖、损失和消融 |
| 工程复现 | 只有“跑代码” | 有环境与命令 | 有版本、日志、指标和停止条件 |
| 研究判断 | 追逐 SOTA | 能列优缺点 | 能结合自身约束做可证伪选择 |

总分 `8-10`：第二阶段通过；`6-7`：补薄弱项后通过；`0-5`：先用速查文件复习再答。

## 8. 下一阶段建议

第三阶段优先进入“可运行的机器人学习实验”，而不是继续横向堆论文：

```text
第一步：云端 CUDA、容器、checkpoint 与 LIBERO 评测。
第二步：固定 baseline，学会记录 seed、成功率、耗时与显存。
第三步：做一个小而可证伪的改动，例如 Future Feature Head。
第四步：只改一个变量，完成 baseline/ablation 对照。
第五步：写成实验报告，而不是只保留运行截图。
```

## 9. 今日输出物

```text
1. 一张第二阶段总路线图
2. 五张核心图
3. 1000 字以内研究判断
4. 终测答案与自评分
5. 下一阶段第一个可执行实验
```

## 10. 过关标准

- 能在 5 分钟内讲清从视频生成到 WAM baseline 的完整主线。
- 能推导核心公式并说明训练/推理差别。
- 能为模型结论指出证据边界。
- 已拥有一个具体、分级、可验收的复现计划。
