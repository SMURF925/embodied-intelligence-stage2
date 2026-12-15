# Stage 2.5 学习计划：15 个主题的带练式动手课

> 目标不是赶完 15 个日历日，也不是闭卷补代码。陌生 API 先学最小例子，再做模仿练习和主实验；一个主题需要两天时就拆开。

## 总目标

完成后应具备四层能力：

```text
实现：能自己写关键模块，而不是只会调用库
观察：能打印 shape、数值范围、loss、显存和耗时
验证：能用测试、对照组和消融判断结论
复现：能冻结版本、跑 checkpoint、保存日志和指标
```

## 新的学习顺序

```text
概念和 shape 预测
-> 当天 3～5 个 API 完整例子
-> 单变量修改
-> 一两行模仿题
-> 主实验 TODO
-> 自动测试
-> 次日 10 分钟重写
```

允许按 H1（API）、H2（伪代码）、H3（完整答案）逐级向 AI 求助。使用完整答案后，要逐行解释 shape、做一个修改实验，并在次日脱离完整答案重写。详见 [`Stage2.5_带练学习法与API地图.md`](Stage2.5_带练学习法与API地图.md)。

每天约 2 小时的新时间分配：

```text
10 分钟：重写昨天一个核心函数
15 分钟：概念和 shape
25 分钟：API 完整例子
20 分钟：模仿练习
35 分钟：主实验与分级求助
15 分钟：测试和记录
```

## Day 0：双机盘点，不计入 15 天

先确认 R9000K 的 GPU 型号、显存、驱动、内存、磁盘和 WSL2 状态。设备确认前不安装两套重复环境。

推荐分工是 Windows 游戏本负责 CUDA 实验，Mac 负责文档、Git 和轻量验证；具体以实际 `nvidia-smi` 为准。

## 第一单元：Transformer 与训练工程

### Day 1：环境、张量与 Scaled Dot-Product Attention

亲手完成：

- 建立隔离 Python 3.12 环境并验证 Windows CUDA 或 Apple MPS；
- 实现 causal mask；
- 实现 scaled dot-product attention；
- 用测试证明未来 token 权重为 0。

产物：环境报告、`day01_attention.py`、测试输出。

### Day 2：Multi-Head Attention 与 Causal Self-Attention

亲手完成：

- 实现 head split / merge；
- 完成 Q/K/V projection；
- 比较单头与多头 shape；
- 检查 mask 广播和 attention row sum。

产物：模块代码、shape trace、单元测试。

### Day 2.5：PyTorch 张量操作预备课（新增桥接课，不占 15 个主题）

先运行完整例子，再做短练习：

- 切片与索引；
- `cat` 与 `stack`；
- `reshape` 与 `permute`；
- 增加长度为 1 的轴与 broadcasting；
- cached causal mask 的绝对位置比较。

产物：`7` 项测试、shape 表、一次单变量修改、次日重写记录。

### Day 3：RoPE 与 KV Cache

代码前置：`arange`、`repeat_interleave`、索引、广播、`cat`、矩阵乘法和 mask。先完成 Day 2.5，不直接跳入完整 forward。

亲手完成：

- 实现二维旋转和多频率 RoPE；
- 实现 prefill 与逐 token decode cache；
- 比较 full forward 与 cached decode 输出；
- 测量有无 cache 的重复计算。

产物：数值等价测试、耗时表、误差解释。

### Day 4：BPE Tokenizer from Scratch

代码前置：先用完整小例子练 `bytes`、tuple、dict/Counter 和列表切片；这一天主要是 Python 数据结构，不要求额外 PyTorch API。

亲手完成：

- 在小语料上统计 pair frequency；
- 训练 merge rules；
- 实现 encode/decode；
- 比较不同词表大小的平均序列长度。

产物：词表、merge 记录、长度曲线。

### Day 5：训练 Tiny GPT

代码前置：先分别运行 `nn.Embedding`、`ModuleList`、`cross_entropy`、`multinomial` 和 `cat` 的最小例子，再组合模型。

亲手完成：

- 组合 embedding、RoPE、causal MHA、MLP 和 LM head；
- 在小文本上训练；
- 保存 loss 曲线和 checkpoint；
- 使用 temperature / top-k 采样文本。

产物：checkpoint、训练日志、三组采样结果。

### Day 6：训练工程实验

代码前置：先观察 `named_parameters()`、`.grad`、优化器 `zero_grad/step` 和 `clip_grad_norm_` 的小例子，再做训练对照。

亲手完成：

- 观察 fp32 与 autocast 的 dtype、时间和内存；
- 制造梯度爆炸并使用 gradient clipping；
- 用梯度累积模拟更大 batch；
- 用参数量、token 数和耗时做一个迷你 scaling 表；
- 阅读 DDP all-reduce 入口，必要时用 CPU 双进程做最小实验。

产物：对照表、梯度范数曲线、训练工程结论。

## 第二单元：视频生成动手实验

### Day 7：视频张量、3D 压缩与 Spacetime Patch

代码前置：用小张量练 `reshape/permute`，再单独运行一次 `Conv3d/ConvTranspose3d`，确认每个轴代表什么。

亲手完成：

- 生成移动方块小视频；
- 操作 `[B,C,T,H,W]` 张量；
- 用小型 3D autoencoder 压缩和重建；
- 实现 spacetime patchify / unpatchify；
- 手算并验证 token 数变化。

产物：原视频、重建视频、shape 表、重建误差。

### Day 8：Toy Video Diffusion 与文本条件

代码前置：先练 `linspace`、`cumprod`、按 batch 取值与广播、`randn_like`、`randperm`。

亲手完成：

- 给 video latent 加噪；
- 实现简单 noise schedule 和去噪训练；
- 把一个离散文本条件注入 denoiser；
- 比较有条件与打乱条件的结果。

产物：去噪过程图、loss 曲线、condition shuffle 对照。

### Day 9：一次真实开源视频推理

代码前置：先练 Python 的 `dataclass`、`Path` 与 JSON 保存/读取；这一天不靠补复杂 PyTorch TODO 评价完成度。

二选一：

- 云端 GPU 跑 CogVideoX / Diffusers 最小推理；
- 若暂时没有 CUDA，先完成官方 pipeline 代码审计，再在可用云端补跑。

必须定位：VAE encode/decode、Transformer/DiT、Scheduler、文本条件、最终导出视频。

产物：生成视频、冻结版本、完整命令、显存与耗时、代码定位表。

## 第三单元：Latent Action

### Day 10：Genie 式 Latent Action 小实验

代码前置：先练坐标网格、布尔索引、`argmin` 和计数，再组合聚类与干预。

亲手完成：

- 创建上下左右移动方块数据；
- 用相邻帧差异提取 transition feature；
- 将 feature 量化为离散 code；
- 检查每个 code 对应的真实移动方向；
- 干预 code，观察生成下一帧变化。

产物：codebook、混淆矩阵、干预视频。

### Day 11：LAPA 三阶段小实验

代码前置：先练 `state_dict/load_state_dict`、`cross_entropy` 和 `no_grad`，理解复制参数与共享同一对象的区别。

亲手完成：

```text
阶段 1：(o_t,o_(t+1)) -> latent code
阶段 2：(o_t,language) -> latent code
阶段 3：(o_t,language) -> real action
```

比较 latent 预训练与直接小数据动作训练。

产物：三阶段 checkpoint、动作准确率表、失败样例。

## 第四单元：动作表征与 WAM 验证

### Day 12：Binning、DCT/FAST 与 Flow Matching

代码前置：先练 `clamp/floor`、余弦矩阵乘法、broadcasting 和 `cat`，每类表示先做一个数值很小的手算例子。

亲手完成：

- 连续动作 256-bin encode/decode 与量化误差；
- 对 action chunk 做 DCT、量化和逆变换；
- 训练二维多峰动作的 toy Flow Matching；
- 比较三种表示的误差、长度和推理步骤。

产物：误差表、频谱图、Flow 采样散点图。

### Day 13：Toy Joint WAM

代码前置：先练 `rand/randperm`、MSE 和一个十行以内的优化器循环。

亲手完成：

- 构造 `(state, action, next_state)` 数据；
- 训练 Action Head + Future Head；
- 比较 action-only 与 joint-loss；
- 做 Action Shuffle 和 Future-Loss Ablation。

产物：四组实验表、耦合证据、不能支持的结论。

### Day 14：闭环规划与 Model Exploitation

代码前置：先练 `clamp/relu/argmax` 和简单 `dataclass`，再进入闭环 rollout。

亲手完成：

- 使用 learned world model rollout 候选动作；
- 选择预测 value 最高的动作；
- 人为加入模型乐观偏差；
- 观察 Planner 如何放大误差；
- 尝试不确定性惩罚或限制候选范围。

产物：成功率对照、失败轨迹、修正方法。

## 第五单元：真实 Baseline

### Day 15：VLA/WAM Checkpoint L1

代码前置：复习 `dataclass/asdict`、JSON、路径和运行证据等级；真实模型的 API 以官方示例为准，不要求凭记忆写调用方式。

主路线：Cosmos Policy + LIBERO。

备选：iVideoGPT 64×64 action-conditioned checkpoint。

最低验收：

```text
固定 commit 和环境
-> 加载官方 checkpoint
-> 输入官方样例
-> 保存有效输出
-> 记录 shape、NaN/inf、范围、显存和耗时
-> 改变输入并检查响应
```

有资源时继续一个任务、固定 seeds 的 L2 小评测。

产物：完整复现日志、输出文件、失败记录和 Stage 2.5 报告。

## 强制产出清单

- [ ] 至少 25 个自动测试；
- [ ] 一个可采样 tiny GPT；
- [ ] 两个视频实验，其中至少一次是真实开源 pipeline；
- [ ] 一个可干预的 latent action toy system；
- [ ] 三种 action representation 对照；
- [ ] 一组 Action Shuffle / Future-Loss Ablation；
- [ ] 一个真实 checkpoint 的 L1 记录；
- [ ] 一份失败案例总结。

## 总过关标准

```text
概念答案不计分。
代码与测试：30%
实验记录与可视化：25%
对照和消融：25%
真实 baseline 复现：20%
```

总分达到 75%，且真实 checkpoint L1 或明确记录的硬件阻塞与备选 L1 至少完成一个，Stage 2.5 才通过。

API 名称能否默写不单独计分。使用 AI 完整答案也不扣分；无法解释关键 shape、没有修改实验、隔天不能重写核心逻辑时，该题才需要继续学习。
