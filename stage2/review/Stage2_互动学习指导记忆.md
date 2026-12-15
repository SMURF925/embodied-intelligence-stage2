# Stage 2 互动学习指导记忆

> 用途：记录当前学习进度、有效的讲解方式、已经掌握的概念和需要持续复习的薄弱点。以后继续 Stage 2 时，先读本文件，再按当天 `daily/DayX_开始学习.md` 推进。

## 1. 学习者当前状态

- 正在学习具身智能 Stage 2，主线是：Transformer / 训练工程 → 视频生成 → latent action → WAM / VLA → baseline 复现。
- 更适合“先直觉、再公式、再机器人例子”的讲解顺序。
- 能较快抓住模块功能，但容易把直觉表达得过于宽泛，需要追问具体的机制和因果链。
- 当前不需要一次性灌输大量推导；适合每次学习一个小节，回答后立刻纠正，再进入下一节。
- 示例尽量使用机器人操作任务，例如“拿起红色方块”“把蓝色杯子放到红色方块旁边”。

## 2. 固定互动流程

每个学习日按以下方式进行：

1. 读取当天 `stage2/daily/DayX_开始学习.md`。
2. 将内容拆成若干小节，每次只讲一个核心概念。
3. 每节采用“直觉 → 公式或尺寸 → VLA/WAM 例子”的顺序。
4. 每节结束提出 1～3 个不查资料的问题，优先让学习者用自己的话回答。
5. 收到回答后先判断正确部分，再指出需要精确化的术语或因果关系。
6. 不因为表述不标准就判错；先保留正确直觉，再升级成可以写进笔记的表达。
7. 当天最后进行综合自测；若分段问题已经覆盖同一过关目标，直接利用已有回答评分，不再逐题重复。终测只补充尚未覆盖的综合、迁移或应用问题。
8. 最终自测后增加 2～4 道历史薄弱点复习题，从本文件记录的旧错题中轮换抽查，避免只会当天内容、旧知识持续遗忘。
9. 根据整天的真实回答生成：完整笔记、5 句总结、薄弱点和过关判断；历史复习中再次答错的内容继续保留为跨日薄弱点。
10. 笔记保存在 `stage2/review/DayX_学习笔记.md`。

## 3. 已完成进度

### Day 1：Stage 2 全局预习

已经建立的主线：

```text
Transformer / 训练工程
→ 视频生成模型
→ latent action
→ WAM 技术路线
→ VLA / π 系列 action head
→ baseline 复现
```

需要长期保留的区别：

```text
视频生成：预测未来长什么样。
VLA：根据视觉和语言直接生成动作。
WAM：建模动作如何改变未来，并支持动作生成、选择或评估。
```

### Day 2：Transformer 总览

状态：基本过关。

已经掌握：

- 原始文本、图像和机器人状态需要先编码成 token embeddings。
- Q：我想找什么信息。
- K：我有什么信息能与你匹配。
- V：匹配后我能提供什么实际内容。
- Attention 负责不同 token 之间的信息交换。
- MLP 负责逐 token 非线性加工已经汇总的信息。
- Residual 的直觉是“保留原始文件，再添加增量修改”。
- LayerNorm 的主要目标是稳定训练。

Day 2 笔记：`stage2/review/Day2_学习笔记.md`

## 4. 当前薄弱点

### 4.0 Day 3 新增：Q/K/V 的精确来源

学习者能够正确解释 Q/K/V 的角色，但在回答来源时曾说“从 Transformer 架构中来”。需要强化：

```text
Q = XW_Q
K = XW_K
V = XW_V
```

`X` 是输入 embeddings，三个 `W` 是通过训练学习到的参数矩阵。Q/K/V 的自然语言含义是角色类比，不是人工固定语义。

### 4.1 “格式统一”不能代替完整解释

学习者容易说：不同数据经过编码器变成 Transformer 可以处理的格式。这是正确的第一步，但后续要继续追问：

- token embeddings 的形状是什么？
- Attention 如何建立 token 之间的关系？
- 输出头如何把内部表示变成动作、未来状态或 value？

### 4.2 Residual 的因果链需要加强

不能只记“去掉 residual 会训练不稳定”。需要复述：

```text
去掉 residual
→ 每层需要直接重写表示
→ 原信息和梯度缺少快捷路径
→ 深层网络更难优化
→ 可能训练退化或丢失重要信息
```

### 4.3 LayerNorm 稳定的是激活值

学习者曾表述为“稳定内部参数的范围”，需要持续纠正：

```text
LayerNorm 稳定的是每个 token 的隐藏表示或激活值的中心与尺度，
不是直接归一化模型的权重参数。
```

### 4.4 VLA 与 WAM 不能只按“是否输出动作”区分

- 仅仅输出动作也可能是 VLA policy。
- WAM 更强调动作条件下的世界变化、未来预测以及动作后果评估。

### 4.5 Attention 行方向的主语

需要持续区分：注意力矩阵第 `i` 行是 token `i` 作为查询者对所有 token 的权重；Attention 输出第 `i` 行是 token `i` 从全部 V 汇总得到的新表示，不是 token `i` 被其他 token 汇总的结果。

### 4.6 Day 4 新增：Mask 在 softmax 前的完整原因

学习者能画 causal mask，也知道需要在 softmax 前处理，但解释曾停留在“为了不影响 softmax”。需要强化：

```text
未来分数设为 -inf
→ 未来位置不进入 softmax 分母
→ 未来权重严格为 0
→ 合法位置重新归一化且权重总和为 1
```

Day 12 历史复习时仍只记得“softmax 后接近 0”。Day 13 已能准确复述 `exp(-inf)=0`、未来项不贡献分母、未来权重严格为 0、合法位置重新归一化且总和为 1。调整为低频间隔回访。

### 4.7 Decode 的并行性

“Decode 不并行”只表示不同生成 token 的步骤必须串行。单个步骤内部的多个 head、矩阵运算和硬件计算仍然可以并行。

### 4.8 Day 5 新增：空间结构与动作因果的边界

学习者能理解图像 patch 需要二维位置，但曾把单张图片的二维位置直接称为“图片因果逻辑”。需要区分：

- 二维/三维位置主要描述空间结构和相对位置。
- 动作因果需要时间序列、动作信息和 `o_t、a_t、o_(t+1)` 的正确对齐。

### 4.9 RoPE 的准确措辞

RoPE 中抵消的是 Q/K 的“共同旋转”部分，剩下的旋转关系依赖 `(j-i)theta`。位置角色来自旋转后的点积关系，不是人为把 `j-i` 直接附加到分数中。

### 4.10 Day 6 新增：Tokenizer 的三个边界

- Tokenizer 处理的是字符串并产生 token IDs，不只是把完整单词编号。
- BPE 合并的是当前最高频的相邻符号对，不是任意相邻字符。
- 词表较小时变长的是 token 序列 `seq_len`，不是单个 embedding 的维度 `d_model`。

### 4.11 推理时不能随意修改 Tokenizer

学习者知道 encode 不应重新训练规则，但理由曾停留在“浪费时间”。需要强化固定对应关系：

```text
Tokenizer 的 token ID
↔ Embedding 表的行
↔ 输出分类层的类别
```

改变 merge 规则或 ID 映射会破坏模型已经学到的接口。

### 4.12 Day 7 新增：AdamW 解耦的边界

学习者曾多次只能宽泛地说“与自适应调整分开”。Day 20 首次完整回答：Adam 更新和 weight decay 都作用于最终参数；解耦表示 `lambda*w` 不进入 Adam 的一阶/二阶矩统计和自适应缩放。由高频薄弱点调整为间隔复习，后续仍需确认长期记忆。

### 4.13 Loss Scaling 的目标

当前最需要复习：

```text
Loss scaling 主要防止 FP16 小梯度 underflow 为 0；
更新前 unscale 是为了恢复真实梯度；
scale 过大反而可能导致 overflow。
```

### 4.14 混合精度的加速来源

低精度通常不改变算法所需的矩阵乘法次数。加速主要来自更小的数据存储、更低的显存带宽压力，以及 GPU 低精度计算单元的更高吞吐。

### 4.15 Day 8 新增：DDP 同步对象

学习者在最终自测中将 all-reduce 说成同步参数。必须强化：

```text
All-reduce 同步局部梯度，不直接同步模型参数。
相同初始参数 + 相同同步梯度 + 相同 optimizer step
→ 每张 GPU 的参数继续保持一致。
```

同时区分：backward 计算梯度，optimizer 使用梯度更新参数，不说“更新梯度”。

### 4.16 Attention 是二次增长

`seq_len` 翻倍会使标准 Attention score 矩阵约变为 4 倍，这是 `O(n²)` 的二次增长，不是指数增长。

### 4.17 Day 9 新增：Exposure Bias 的完整因果链

学习者最初只记得“小错误不断累计”，需要持续强化根因：

```text
训练使用数据集真实历史
→ 推理只能使用模型自身生成历史
→ 训练与推理的输入分布不一致
→ 模型不熟悉自己的错误状态
→ 长时误差不断累积
```

Self-Forcing 的关键不是简单“继续生成”，而是训练时也让模型使用自己的 rollout 历史。

### 4.18 视频生成与 WAM 的能力边界

空间理解和视频预测只是基础。普通视频生成走向 WAM 时，至少要检查：动作条件、可执行动作空间对齐、候选动作评估与规划、因果低延迟推理、真实观察闭环。

### 4.19 Day 10 新增：Spacetime Patch 的切分轴

Spacetime patch 沿 `T、H、W` 切视频 latent；`C` 是每个 patch 内保留的 latent 特征通道。不要把它含混地说成“切小的 CTHW token”。

### 4.20 Self-Attention 与 Cross-Attention 的来源

学习过程中曾把二者合并，复测后已纠正。继续固定：

```text
视频 Self-Attention：Q/K/V 都来自视频 tokens
文本 Cross-Attention：Q 来自视频，K/V 来自文本
```

Attention 输出数量由 Query 数量决定；`N` 个视频 Query 查询 `M` 个文本 token 时，权重矩阵是 `[N,M]`，输出仍是 `N` 个视频表示。

### 4.21 Day 11 新增：Foundation Model 的精确定义

不要把 Foundation Model 只理解成“大模型”或“大规律模型”。关键是：在大规模、多样数据上预训练形成通用基础，可以复用并通过后训练或微调适配多个下游任务。

### 4.22 Policy、WAM 与 Planner 的职责

```text
Policy：根据观察和目标提出动作或候选动作
WAM：预测候选动作造成的未来
Planner：搜索、比较预测结果并选择动作
```

系统可以集成这些功能，但讲解和分析时不能把三种逻辑职责混为一谈。

### 4.23 Loss Scaling 仍需跨日复习

Day 11 历史复习中再次误答为“防止 overflow”。Day 13 曾准确区分 underflow/overflow；Day 22 间隔复习时记得主要防 underflow，但忘记 unscale 是恢复真实梯度尺度，并只将 scale 太大的问题描述为精度损失。重新调整为高频复习：scale 太大可能 overflow 成 `inf` 并进一步产生 `NaN`。

### 4.24 Day 12 新增：VAE Encode 与 Patch Embedding

最终自测时曾把题目回答成 encode/decode 区别。继续固定：

```text
VAE encode：像素视频 → 压缩 latent
Patch embedding：latent → spacetime tokens
Unpatchify：tokens → latent 网格
VAE decode：latent → 像素视频
```

### 4.25 扩散时间与视频时间

当前已能区分：`T` 是视频帧或 latent 的时间轴，diffusion `timesteps` 是加噪/去噪阶段。后续代码阅读仍需检查变量语义，不能仅凭变量名 `t` 判断。

### 4.26 源码中追踪文本条件

没有名为 `CrossAttention` 的类不等于没有文本注入。继续追踪 `context/txt/encoder_hidden_states` 的投影、与视频 token 的拼接、double/single-stream blocks，以及 AdaLN 的 scale/shift 路径。

### 4.27 Day 13 新增：`from_pretrained()` 与 Import

学习者最初将 `from_pretrained()` 理解为“包的导入”；Day 18 和 Day 19 又误以为它会启动预训练。Day 20 已准确回答：它不会启动预训练，而是读取已有模型配置、实例化组件、加载已经训练好的权重并按需组装 Pipeline，用于推理或继续微调。由高频薄弱点调整为间隔复习。

### 4.28 Transformer 与 Scheduler 的职责

```text
Transformer：根据 x_t、t 和条件预测噪声/velocity等去噪目标。
Scheduler：根据当前 latent、timestep 和模型预测，按采样公式计算 x_(t-1)。
```

不要说 Scheduler “预测下一步”或“预测噪声”。

### 4.29 Prompt 编码的终点

Text Encoder 的输出本身就是 prompt embeddings。正确链路是 `prompt → tokenizer → token IDs → Text Encoder → embeddings`，不要在 Text Encoder 后再添加一个含混的“经过 text embedding”步骤。

### 4.30 Day 14 新增：Self-Forcing 不是静态数据增强

不要说成“把自己生成的内容一步步加进训练集”。准确机制是：模型刚生成的前序结果，在同一次训练 autoregressive rollout 中立即成为后续生成的条件，使训练运行方式更接近推理。

### 4.31 块状 Causal Mask

视频的一个时间 chunk 通常包含多个空间 tokens。时间级 mask 中的一个 `1/0` 实际对应一整块 Query/Key 可见子矩阵，因此是块状下三角，而不是假设每个时间位置只有一个 token。

### 4.32 LAPA 三阶段监督变化

Day 22 历史复习时已经遗忘。需要高频固定：

```text
阶段 1：真实 o_(t+1) 提供重建监督，提取 z_t
阶段 2：z_t 作为伪标签，训练 (o_t,l) → z_t
阶段 3：真实 a_t 作为标签，微调 (o_t,l) → a_t
```

## 5. 讲解时的术语边界

- 不把 token ID 和 embedding 混为一谈：ID 是离散编号，embedding 是连续向量。
- 不说 MLP “混合不同 token”：跨 token 混合发生在 Attention；MLP 逐 token 工作。
- 不说普通 Transformer block 中的 MLP 直接生成动作：通常是输出 action head 负责动作预测。
- 不把 LayerNorm 称为增加模型智能的核心模块；它主要改善数值稳定性和优化条件。
- 不把 residual 描述成绝对保证网络不会变差；它只是提供容易学习的恒等路径和梯度快捷路径。
- 不把 WAM 简化为多模态 token 化；还要强调动作与未来世界变化的建模。

## 6. Day 3 学习结果

Day 3 主题：Multi-Head Attention。状态：基本过关。

开始时先用 Day 2 已有直觉连接到矩阵：

```text
Q / K / V 的角色直觉
→ Q = XW_Q, K = XW_K, V = XW_V
→ 单个 token 的向量尺寸
→ 整个序列的矩阵尺寸
→ QK^T 得到 token 两两匹配矩阵
→ softmax 逐行产生权重
→ 权重乘 V 得到每个 token 的新表示
→ 多个 head 从不同子空间学习不同关系
```

已经掌握：

- 能说明 Q/K/V 不是人工指定语义，而是可学习线性投影。
- 能写出 `[3,4] × [4,2] = [3,2]`。
- 能解释 `[3,2] × [2,3] = [3,3]` 为什么表示 token 两两关系。
- 能说明 softmax 是逐行进行，每一行代表一个查询 token 对所有 key token 的注意力分布。
- 能说明 multi-head 不是重复同一计算，而是在不同投影子空间中学习不同关系。

需要在后续学习开始前复习：

- Q/K/V 的精确来源是 `X` 乘三组可学习参数矩阵。
- 注意力矩阵第 `i` 行和 Attention 输出第 `i` 行都以 token `i` 为查询者。
- 每个 head 的分工由训练形成，不是人工规定。

Day 3 笔记：`stage2/review/Day3_学习笔记.md`

## 7. Day 4 学习结果

Day 4 主题：Causal Mask 与 KV Cache。状态：基本过关。

已经掌握：

- 能画出四 token causal mask：`1000 / 1100 / 1110 / 1111`。
- 知道 causal mask 防止训练时偷看未来，使训练条件与真实生成一致。
- 知道 KV cache 保存每层、每个 head、所有历史 token 的 K/V。
- 能解释历史 K/V 会被未来 Q 反复查询，而历史 Q 通常不再使用。
- 能区分 Prefill 整体处理 prompt 与 Decode 逐 token 生成。
- 能联系机器人场景：mask 保证因果正确性，cache 降低动作生成延迟。

需要在后续学习开始前复习：

- mask 在 softmax 前生效是为了排除未来位置的分母贡献，并对合法位置重新归一化。
- 不同 decode token 的生成步骤必须串行，但单步内部仍有并行计算。

Day 4 笔记：`stage2/review/Day4_学习笔记.md`

## 8. Day 5 学习结果

Day 5 主题：RoPE / 位置编码。状态：基本过关。

已经掌握：

- 知道纯 Attention 只有内容 embedding 时缺少可靠的顺序信息。
- 能区分 Absolute 加到输入 embedding、Relative Bias 加到 Attention score、RoPE 旋转 Q/K。
- 知道 RoPE 主要改变方向而不改变向量长度。
- 能说明两个位置的共同旋转在点积中抵消，剩下与 `j-i` 有关的相对角度。
- 能把位置编码联系到图像空间、视频时间和动作顺序。

需要在后续学习开始前复习：

- 空间结构不等于动作因果；因果学习需要正确的观测—动作—结果时间对齐。
- WAM 的位置类型应完整包含文本顺序、图像/机器人空间、视频时间和动作时间。

Day 5 笔记：`stage2/review/Day5_学习笔记.md`

## 9. Day 6 学习结果

Day 6 主题：BPE Tokenizer。状态：基本过关。

已经掌握：

- 能区分 tokenizer 的 token IDs 输出与 Embedding 的向量输出。
- 能手算 `robot / robots / robotic` 的三次 BPE merge。
- 知道 BPE 训练得到 token 词表和有顺序的 merge 规则。
- 能区分 encode 与 decode。
- 能说明小词表和大词表的主要权衡。
- 能联系 action tokenizer 的控制精度、复杂度和时间粒度。

需要在后续学习开始前复习：

- BPE 每次选择最高频的相邻符号对。
- 词表小使 token 序列更长，不是 embedding 向量维度更长。
- 固定 tokenizer 的核心原因是 ID、Embedding 表和输出层之间的训练对应关系。

Day 6 笔记：`stage2/review/Day6_学习笔记.md`

## 10. Day 7 学习结果

Day 7 主题：AdamW、混合精度、Loss Scaling 与梯度裁剪。状态：基本过关。

已经掌握：

- 知道 Adam 使用当前与历史梯度统计形成自适应更新。
- 知道 weight decay 持续将非零参数向 0 收缩。
- 能解释低精度减少张量存储，并存在 underflow/overflow 风险。
- 能计算 global norm clipping 的整体缩放比例，并理解方向保持。
- 知道裁剪阈值太小会使模型长期更新不足。
- 知道四项技术改善的是训练过程而非模型结构。

需要在后续学习开始前复习：

- AdamW 解耦的是 weight decay 与 Adam 的动量/自适应缩放路径，不是两项对参数互不影响。
- Loss scaling 防的是 FP16 小梯度 underflow；unscale 恢复真实更新尺度。
- Mixed precision 提高硬件与存储效率，并非简单减少数学计算次数。

Day 7 笔记：`stage2/review/Day7_学习笔记.md`

## 11. Day 8 学习结果

Day 8 主题：DDP 与 Scaling Law。状态：基本过关。

已经掌握：

- 知道 DDP 每张 GPU 保存完整模型，并并行处理不同数据。
- 能计算含梯度累积的 global batch。
- 能解释 global batch 增大后每个 epoch 的参数更新次数减少。
- 能用 `C ∝ N×D` 的直觉解释模型、数据与算力匹配。
- 知道固定算力下超大模型可能因数据和训练步数不足而 undertrain。
- 知道 DDP 不能直接解决单卡放不下完整模型的问题。

需要在后续学习开始前复习：

- All-reduce 同步的是梯度，不是参数。
- Attention token 数翻倍约增加到 4 倍，是二次增长而非指数增长。
- 小算力 baseline 选择除参数和显存外，还需 checkpoint、代码、数据、评测和逐步执行策略。

Day 8 笔记：`stage2/review/Day8_学习笔记.md`

## 12. Day 9 学习结果

Day 9 主题：视频生成总路线。状态：基本过关。

已经掌握：

- 能区分时间一致性与物理合理性。
- 能说明 DDPM 是扩散生成范式、DiT 是 Transformer backbone，二者可以组合。
- 能概括 Sora、CogVideoX 和 Open-Sora 的主要定位。
- 能解释 CausVid 的双向 teacher 到快速因果 student 的蒸馏路线。
- 复测后能列出 WAM 所需的动作条件、动作空间对齐、规划、低延迟和闭环能力。

需要在后续学习开始前复习：

- Exposure bias 的根因是训练使用真实历史而推理使用自生成历史，不只是“误差会累计”。
- Self-Forcing 在训练时使用模型自己的 rollout 历史来缩小这种分布差异。
- 空间理解不能代替 WAM 的动作评估、规划和真实闭环接口。

Day 9 笔记：`stage2/review/Day9_学习笔记.md`

## 13. Day 10 学习结果

Day 10 主题：从图片 DiT 到视频 DiT。状态：基本过关。

已经掌握：

- 能解释 `[C,H,W]` 与 `[C,T,H,W]` 的维度含义。
- 能计算 image patch 和 spacetime patch 的 token 数及展平元素数。
- 能写出 3D VAE 减少 latent、token、Attention 成本与显存的因果链。
- 能区分视频 self-attention 与文本 cross-attention，并判断权重矩阵与输出形状。
- 能列出全局条件、action tokens、时间对齐 embeddings 三种动作注入方式。
- 能区分 VLA 的动作输出与 action-conditioned WAM 的动作后果预测。

需要在后续学习开始前复习：

- Cross-attention 是视频 Q 查询文本 K/V；不要把两种 Attention 的来源混在同一次计算中。
- 输出 token 数量由 Query 数量决定。
- 3D VAE 是学习到的时空压缩，patchify 是 latent 到 token 的分组与投影。

Day 10 笔记：`stage2/review/Day10_学习笔记.md`

## 14. Day 11 学习结果

Day 11 主题：Sora / Cosmos 技术报告思想。状态：基本过关。

已经掌握：

- 能完整复述 Sora 的压缩、spacetime patches、Diffusion Transformer 和 decoder 链路。
- 知道统一的是视觉 token 接口，不是强制所有视频具有相同序列长度。
- 能区分视频视觉真实感、时间一致性、物理合理性和动作可控性。
- 能区分普通视频生成、world simulator、action-conditioned WAM 和完整机器人控制系统。
- 能列出视频模型进入控制循环所需的五项接口。

需要在后续学习开始前复习：

- Foundation 强调通用预训练、复用和下游适配，不只是规模大。
- Policy 提出动作，WAM 预测动作后果，Planner 比较并选择。
- Loss scaling 主要防止 FP16 小梯度 underflow；该点在历史复习中再次答错。

Day 11 笔记：`stage2/review/Day11_学习笔记.md`

## 15. Day 12 学习结果

Day 12 主题：Open-Sora / CogVideoX 代码结构。状态：基本过关。

已经掌握：

- 能沿 VAE、加噪、patch embedding、DiT、unpatchify、scheduler 和 decoder 画出总体数据流。
- 能解释 `forward(x, timesteps, context)` 三类输入，并区分扩散 timestep 与视频时间 `T`。
- 能用 token 数公式计算 spacetime patch 序列长度。
- 能区分标准 cross-attention，并知道没有该类名时应继续追踪 context 的联合注意力和全局条件路径。
- 能列出全局条件、action tokens、时间对齐 embeddings 三个动作改造接口。

需要在后续学习开始前复习：

- VAE encode 是 pixels 到 latent，patch embedding 是 latent 到 tokens。
- 完整扩散推理包含 DiT 预测、scheduler 更新和多步循环。
- Underflow/overflow 的精确定义，以及 causal mask 对 softmax 分母和合法位置归一化的影响。

Day 12 笔记：`stage2/review/Day12_学习笔记.md`

## 16. Day 13 学习结果

Day 13 主题：读通 CogVideoX 视频生成推理。状态：基本过关。

已经掌握：

- 能列出 tokenizer、text encoder、transformer、scheduler、VAE 五个 Pipeline 组件。
- 能复述随机 latent、Transformer 预测、CFG、scheduler 更新、多步循环、VAE decode 和 MP4 导出。
- 能区分 `num_inference_steps`、`num_frames` 和 `fps`。
- 能解释 CFG 差值方向以及 negative prompt 不是硬约束。
- 能列出 prompt、全局条件、action tokens 和时间对齐 embeddings 四种动作注入层次。

需要在后续学习开始前复习：

- `from_pretrained()` 是实例化、加载权重和组装 Pipeline，不是普通 import。
- Transformer 负责预测，Scheduler 负责按公式更新 latent。
- Text Encoder 的输出本身就是 prompt embeddings。

历史复习：Day 13 已准确回答 causal mask、underflow/overflow 和 VAE/patch 四接口，三项降低为低频间隔回访。

Day 13 笔记：`stage2/review/Day13_学习笔记.md`

## 17. Day 14 学习结果

Day 14 主题：CausVid / Self-Forcing。状态：基本过关。

已经掌握：

- 能区分双向离线生成与因果流式生成，并知道双向依赖未来 latent 不等于看到真实未来帧。
- 能画四个时间 chunk 的 causal mask。
- 能复述双向多步 Teacher 到因果 Few-step Student 的蒸馏路线。
- 能区分 Few-step 减少采样步骤与 KV cache 减少历史重复计算。
- 能说明 CausVid 改善速度和因果性、Self-Forcing 缩小 train–test gap。
- 能区分纯 streaming 与执行后使用真实观察纠正的 closed loop。

需要在后续学习开始前复习：

- Self-Forcing 使用的是同一次训练 rollout 中的自生成历史，不是静态生成数据集。
- 块状 causal mask 的每一块对应一个时间 chunk 内的多个空间 tokens。
- AdamW 解耦的是 weight decay 与 Adam moment/adaptive scaling 路径，不是两者对参数完全互不影响。

历史复习：LayerNorm 通过；AdamW 解耦未通过，继续高频抽查。

Day 14 笔记：`stage2/review/Day14_学习笔记.md`

## 18. Day 15 学习结果

Day 15 主题：视频生成到 WAM 的桥接总结。状态：基本过关。

已经掌握：

- 能把 DDPM、DiT、Sora/Cosmos、CogVideoX/Open-Sora、CausVid/Self-Forcing 串成完整技术路线。
- 知道 Video DiT 还需 VAE、文本编码器、scheduler 和采样循环才能组成完整视频生成系统。
- 能列出 action condition、action space alignment、causal streaming、closed loop、planning/value/policy interface、real robot data/evaluation 六个缺口。
- 能选择时间对齐 action embedding，并说明它有助于学习动作与结果之间的关系。
- 知道 WAM 除未来视频外还应输出 success/value/risk 等评价。
- 理解 latent action 可以从无动作视频中提取潜在状态转移因素，但不能保证直接对应可执行机器人动作。

需要在后续学习开始前复习：

- 因果流式根据模型历史向前生成；真实闭环还必须在执行后读取新的真实观察并纠偏。
- 使用少量带动作数据形成 `(z_t,a_t)` 配对，训练 latent-to-action 映射器并进行控制验证。
- AdamW 解耦的完整对象是一阶/二阶矩统计与自适应缩放路径。
- Transformer 预测噪声或 velocity；Scheduler 使用当前 latent、时间步和预测计算下一 latent。
- `from_pretrained()` 负责加载配置、权重并实例化组件，不是普通 import。

历史复习：AdamW 部分通过，继续高频抽查；Scheduler 忘记，Transformer 职责表述过宽，列为高频复习项。

Day 15 笔记：`stage2/review/Day15_学习笔记.md`

## 19. Day 16 学习结果

Day 16 主题：Genie 与 Latent Action Model。状态：基本过关。

已经掌握：

- 理解 latent action 是从相邻状态变化中学习的潜在转移因素，不是真实动作标签的直接恢复。
- 能区分 Video Tokenizer 表示画面、Latent Action Model 表示变化、Dynamics Model 预测未来。
- 理解 VQ 中连续 `h_t`、离散 `z_t` 和连续 codebook embedding `e_(z_t)` 的区别。
- 能区分训练时根据前后状态反推 `z_t` 与交互时主动选择 `z_t`。
- 知道 latent action 可控制生成但没有天然的机器人单位、坐标系和硬件语义。
- 在应用题中能正确识别 Policy、Dynamics Model 与 Planner。

需要在后续学习开始前复习：

- VQ 距离手算时注意负数相减；本次 `d2` 曾误算，正确值为 `5.65`。
- Policy 提出候选动作，Planner 根据 WAM 预测的价值和风险比较选择。
- 自回归 streaming 是推理方式，Self-Forcing 是训练方法，closed loop 使用执行后的真实观察纠偏。
- latent action 到真实动作需要少量 `(z_t,a_t)` 配对数据学习映射并验证控制安全性。

历史复习：Transformer 与 Scheduler 的职责已准确回答，调整为间隔复习；streaming 名称遗忘并与 Self-Forcing 混淆，继续高频复习。

Day 16 笔记：`stage2/review/Day16_学习笔记.md`

## 20. Day 17 学习结果

Day 17 主题：Latent Action 的歧义与能力边界。状态：基本过关。

已经掌握：

- 能举出游戏角色、机械臂和移动机器人的一状态多未来例子。
- 理解 latent action 指定未来变化分支、降低不确定性，但不保证未来完全确定。
- 能解释仅凭相邻 RGB 状态无法唯一恢复真实动作。
- 能区分可重建、可控、可解释、可执行四类能力。
- 能根据 code 使用频率与熵判断明显的 codebook collapse。
- 知道高熵和良好重建不能保证 code 表示 agent 动作或适合机器人控制。

需要在后续学习开始前复习：

- 可控测试需要同时检查不同 code 的差异与相同 code 的重复稳定性。
- 可解释测试关注同一个 code 在不同场景中的语义一致性。
- 排除相机干扰需同时设置 agent-only 和 camera-only 干预对照。
- AdamW 解耦需完整说出一阶矩、二阶矩和自适应缩放路径。

历史复习：streaming、Self-Forcing、closed loop 已准确区分，调整为间隔回访；AdamW 仍只能答出宽泛的“自适应梯度”，继续高频抽查。

Day 17 笔记：`stage2/review/Day17_学习笔记.md`

## 21. Day 18 学习结果

Day 18 主题：LAPA，把 Latent Action 接到机器人 VLA。状态：基本过关。

已经掌握：

- 能复述 Latent Action Quantization、Latent Pretraining、Action Fine-tuning 三阶段。
- 理解阶段 1 用下一帧提取伪标签，阶段 2 只用当前观察和语言预测 `z_t`，阶段 3 用真实动作监督微调。
- 能手算 L1 重建损失和连续动作平方误差，并在复测中理解正确类别概率越高、负对数损失越小。
- 能说明固定 `z → a` 查表不足，因为真实动作依赖状态、机器人结构、坐标系和控制接口。
- 理解 latent action 共享的是视觉状态变化先验，可帮助但不能保证跨 embodiment 迁移。
- 能说明 LAPA 相比全程有标签 VLA 的数据优势：大量无动作视频预训练加少量真实动作微调。

需要在后续学习开始前复习：

- 阶段 3 中真实 `a_t` 是监督目标，不是模型输入。
- LAPA 预测 `z_t` 是阶段 2 的预训练任务，最终目标是输出真实机器人动作。
- `from_pretrained()` 加载已有配置和权重并实例化组件，不是启动预训练。
- 负对数损失中正确标签概率越高，损失越小。

历史复习：Policy、WAM、Planner 已准确区分；`from_pretrained()` 仍理解为“启动预训练”，列为高频复习项。

Day 18 笔记：`stage2/review/Day18_学习笔记.md`

## 22. Day 19 学习结果

Day 19 主题：Genie / LAPA 与 Latent Action 小结。状态：基本过关。

已经掌握：

- 能区分 `q_phi(z|o_t,o_(t+1))`、`pi_theta(z|o_t,l)` 和 `pi_theta'(a|o_t,l)` 的输入输出。
- 理解监督信号从真实未来状态到 latent-action 伪标签，再到真实动作标签的变化。
- 能比较 Genie 与 LAPA 的共同核心、最终目标和控制接口。
- 能解释 inverse model 依赖未来状态，不能直接作为部署 Policy。
- 能根据具体现象诊断 codebook collapse、相机污染、动作对齐失败和长时误差累积。
- 知道真实 closed-loop 成功率和安全性是 latent-to-real 路线的最终验证。

需要在后续学习开始前复习：

- AdamW 解耦需完整说出一阶矩、二阶矩统计和自适应缩放。
- `from_pretrained()` 加载已有配置和权重，不启动预训练。
- Perplexity 近似有效 code 数，但高 perplexity 不保证动作语义正确。

历史复习：Transformer 与 Scheduler 已准确回答，调整为低频；AdamW 仍为部分通过；`from_pretrained()` 再次答错，继续高频抽查。

Day 19 笔记：`stage2/review/Day19_学习笔记.md`

## 23. Day 20 学习结果

Day 20 主题：WAM 定义与问题版图。状态：基本过关。

已经掌握：

- 能写出 VLA、action-conditioned World Model 与 WAM 的输入输出和核心问题。
- 理解 WAM 的关键是动作与未来状态的实质耦合，不是简单增加动作和视频两个输出头。
- 能解释联合分布的“先动作后未来”和“先未来后动作”两种分解。
- 能区分 Policy、VLA、World Model、Simulator 和 WAM。
- 能画出 Cascaded 与 Joint WAM，并说明模块复用、接口误差、数据同步和损失平衡等权衡。
- 能用闭环流程定义 WAM，并知道独立 Planner 不是定义上的必要条件。

需要在后续学习开始前复习：

- 两个输出分支只有在动作条件、后果约束和时间对齐上发生耦合，才形成 WAM 的核心关系。
- Cascaded 中要分别检查未来是否可实现，以及 inverse dynamics 是否能生成正确真实动作。
- Joint 中重点检查多模态时间同步与 state/action loss 权重平衡。

历史复习：AdamW 解耦和 `from_pretrained()` 本次均准确通过，由高频调整为间隔复习。

Day 20 笔记：`stage2/review/Day20_学习笔记.md`

## 24. Day 21 学习结果

Day 21 主题：WAM 技术路线与分类坐标。状态：基本过关。

已经掌握：

- 能说明 Cascaded/Joint 比较模块耦合，AR/Diffusion/Flow 比较输出生成过程。
- 能区分 Pixel、Token、Latent、Feature、Geometry 五种未来表示。
- 能区分 Policy、Simulator、Augmentation 三种系统角色。
- 理解 World-Model-Augmented VLA 部署时不必生成完整 RGB 视频。
- 能用 `(Coupling, Generation, Representation, Usage)` 四元组描述系统。
- 能初步定位 Genie、LAPA、GR-2、π0 和 DreamZero，并在证据不足时保留问号。

需要在后续学习开始前复习：

- Transformer 是架构，不是 Generation 标签；逐 token/时间顺序生成才标为 AR。
- 同一个 World Model 的 Usage 取决于它是直接控制、滚动环境，还是辅助训练/规划。
- 没有核对 action decoder、未来表示和部署流程时，不应强行填满四元组。
- LAPA 使用离散 latent code 不足以单独证明最终动作生成方式是 AR。

历史复习：DDP all-reduce 与小词表影响均准确回答，调整为低频间隔复习。

Day 21 笔记：`stage2/review/Day21_学习笔记.md`

## 25. Day 22 学习结果

Day 22 主题：四条 WAM 路线对比与复现判断。状态：基本过关。

已经掌握：

- 能比较 Cascaded、Joint Diffusion、AR Action WM 和 WM-Augmented VLA 的误差、延迟和算力需求。
- 能解释 Cascaded 的未来生成、inverse dynamics 和真实执行误差链。
- 能说明 Joint state/action loss 失衡的两种退化情况。
- 能区分 AR 量化误差、自回归误差累积与 KV cache 的计算优化作用。
- 能解释 Planner 为什么会放大 World Model 的系统偏差。
- 能完成加权决策表，并选择 WM-Augmented VLA 作为当前单卡初选。
- 理解 Future Feature Head、时间对齐数据和训练期辅助监督的最小实验。

需要在后续学习开始前复习：

- LAPA 三阶段的监督目标变化：真实未来状态 → latent-action 伪标签 → 真实动作。
- Loss Scaling 主要防 underflow；unscale 恢复真实梯度尺度；scale 太大会 overflow/NaN。
- Future Head 中 `a_t` 是动作条件，`o_(t+1)` 是监督答案。
- 自回归错误传播的根因是错误 token 成为后续条件，不是 KV cache 本身。

历史复习：LAPA 三阶段未通过；Loss Scaling 部分通过，两项恢复为高频复习。

Day 22 笔记：`stage2/review/Day22_学习笔记.md`

## 26. Day 23 学习结果

Day 23 主题：π0、Action Expert 与 Flow Matching。状态：基本过关。

已经掌握：

- 能区分 Vision Encoder、VLM Backbone 与 Action Expert 的职责。
- 理解 Action Chunk 一次生成多步动作，可降低 VLA 调用频率并改善连续性和协调性。
- 能说明长 chunk 的开环风险，以及 Receding Horizon 如何利用新观察闭环纠偏。
- 能计算 Flow 直线插值、目标速度和 Euler 更新序列。
- 理解训练时已知真实动作，可构造 `A-epsilon` 监督；推理时没有真实动作，只能从噪声反复积分。
- 能比较直接回归、Flow Matching 和动作 Token 的主要权衡。
- 理解 Flow 的关键优势是表达复杂、连续、多模态动作分布，而不只是提高数值精度。

需要在后续学习开始前复习：

- π0 四维坐标为 `(Policy-only, Flow, no explicit future state, Policy)`。
- Action Chunk 是动作输出的组织形式，不是 Generation 标签。
- Action Expert 输出的是用于更新带噪动作的速度场；最终积分结果才是机器人执行的 action chunk。
- Vision Encoder 输出视觉 embedding/feature，不应默认等同于 VAE 的可重建 latent 压缩。

历史复习：LAPA 三阶段和 Loss Scaling 首轮回答不完整，经定向复测后均准确通过，由高频调整为间隔复习。LAPA 阶段 2 的监督来自阶段 1 生成的 `z_t`，不能输入 `o_(t+1)`；Loss Scaling 的 unscale 恢复 gradient，并在梯度裁剪和优化器更新前执行。

Day 23 笔记：`stage2/review/Day23_学习笔记.md`

## 27. Day 24 学习结果

Day 24 主题：π 系列时间线——从连续控制到可引导与经验学习。状态：基本过关。

已经掌握：

- 能区分 π0、π0-FAST、π0.5、π*0.6 与 π0.7 分别解决的核心问题。
- 能完整复述 FAST 的 `归一化 → DCT → 量化 → 低频优先 → BPE` 流程。
- 理解 DCT 将时域动作变到频域，量化引入离散精度损失，BPE 缩短常见符号组合。
- 能说明 π0.5 中高层文本负责语义分解和长程方向，低层 action chunk 负责真实控制。
- 理解异构 co-training 不要求把 Web 图文等数据强行转换为机器人轨迹。
- 能解释 demonstration、on-policy rollout 和 expert intervention 的不同价值。
- 能计算 Advantage，并说明失败数据在质量区分下用于学习避免失败，而不是直接模仿失败。
- 能解释 π0.7 的 subgoal image 是 Policy 条件，不是模型自己预测的未来。
- 能准确判断 π0.7 是 WAM-adjacent Policy，而不是显式 Joint WAM。

需要在后续学习开始前复习：

- 五代演进关键词：连续控制 → 动作压缩 → 开放泛化 → 经验改进 → 策略引导。
- On-policy rollout 不只提供失败，还覆盖当前 Policy 实际进入的成功、失败、犹豫和恢复状态。
- π*0.6 的标准名称包含星号；Advantage 计算注意基本减法。
- π*0.6 的经验数据作用是通过回报、Advantage 和干预区分质量，改进动作偏好。

历史复习：Flow 训练/推理区别与 AR 错误传播根因在定向复测中准确通过，转为间隔复习。π0 四维坐标仍需随 Flow 主题间隔回访。

Day 24 笔记：`stage2/review/Day24_学习笔记.md`

## 28. Day 25 学习结果

Day 25 主题：OpenVLA、GR-2 与四种动作表征。状态：基本过关。

已经掌握：

- 能解释 OpenVLA 逐维 Binning 的训练接口、量化误差和 quantile 作用。
- 能完整区分 DCT、Quantization 与 BPE 的职责。
- 能根据 LLM scaling、高频控制和跨 embodiment 需求选择 FAST、Flow 或 Future-State。
- 理解 Flow 的训练目标是速度向量 MSE，连续输出仍有预测和积分误差。
- 能复述 GR-2 的互联网视频预训练与机器人轨迹联合微调。
- 理解未来图像分支与动作分支分别提供 dynamics 监督和连续控制接口。
- 能说明双分支联合训练不自动证明强 World-Action 耦合，需要消融验证。
- 能区分 cVAE 一次解码与 Flow 多步积分。
- 理解 Future-State 可共享世界变化先验，但必须补 embodiment-specific Controller。

需要在后续学习开始前复习：

- Binning 计算：`a=0` 不代表第一个 bin；中心解码最大误差约为 `Delta/2`。
- 混合 WAM 完整闭环：Future State 后必须接连续 Action Head，再执行并读取真实新观察。
- π 系列五个标准词：连续控制、动作压缩、开放泛化、经验改进、策略引导。
- DCT 利用时间维度平滑性，不是视觉维度；Flow 预测速度向量，不只是方向。
- GR-2 的未来监督可以改善共享表示，但不能单凭双输出声称掌握物理规律。

历史复习：Advantage 计算与失败数据的作用准确通过，转为间隔复习；π 系列关键词仍不稳，继续近期复习。

新增长期材料：

- 近期速查：`stage2/review/Stage2_近期知识速查_Day20-28.md`
- 累计错题集：`stage2/review/Stage2_错题集.md`

Day 25 笔记：`stage2/review/Day25_学习笔记.md`

## 29. Day 26 学习结果

Day 26 主题：Cosmos Policy 与 DreamZero。状态：基本过关。

已经掌握：

- 能区分 Coupling、Generation、Representation 与 Usage 四个分类维度。
- 理解 Cosmos Policy 通过 Latent-Frame Injection 复用视频 DiT，不使用独立大型 Action Head，但仍需动作编解码。
- 能区分 Policy、World Model 与 Value 三类条件分布。
- 能解释 Diffusion 描述组内去噪，AR/Parallel 描述模态组之间的生成顺序。
- 理解 DreamZero 的 AR 发生在 chunk 之间，Flow 发生在 chunk 内，Joint 表示视频与动作联合生成。
- 能完成联合 Flow 向量插值和目标速度的定向复测。
- 理解执行 chunk 后必须读取真实新观察，避免预测误差长期累积。
- 能说明 Joint / 共享 DiT 不自动保证语义对齐，并掌握 Action Shuffle 与 Future-Loss Ablation。
- 能依据本机、云单卡和云多卡条件制定分层复现顺序。

需要在后续学习开始前复习：

- Cosmos Policy 完整 Usage：Policy / World Model / Value / Planning。
- DreamZero 的主要 Usage 是 Joint WAM Policy，而不是独立 Simulator。
- 联合向量插值必须逐元素计算并检查端点。
- 对齐证据需要干预、打乱、消融或真实执行，不能只看联合 loss。

历史复习：π 系列五个演进关键词本次准确通过；混合 WAM 闭环也能补出 Action Head 与新真实观察，两项继续间隔复习。

近期速查已扩展为：`stage2/review/Stage2_近期知识速查_Day20-28.md`

Day 26 笔记：`stage2/review/Day26_学习笔记.md`

## 30. Day 27 学习结果

Day 27 主题：iVideoGPT、Vid2World 与 WorldVLA。状态：基本过关。

已经掌握：

- 能区分动作作为输入条件的 Simulator 与能够输出动作的 Policy。
- 理解 iVideoGPT 用 Context 保存静态外观、用 Future Dynamic Tokens 压缩相对变化。
- 能解释 iVideoGPT 可支持 Planning/MBRL，但自身不自动成为 Planner 或 Policy。
- 能区分 Vid2World 的 Video Diffusion Causalization 与 Causal Action Guidance。
- 能说明预测 `o_t` 时应注入导致它发生的 `a_(t-1)`。
- 能手算 action guidance，并理解 scale 过大的质量风险。
- 理解 WorldVLA 为什么要平衡 image/action loss。
- 能说明特殊 Action Mask 如何减少错误传播并允许动作并行，以及可能损失的显式动作依赖。
- 能用成本项而不是口号比较 AR 与 Diffusion 延迟。

需要在后续学习开始前复习：

- iVideoGPT 的 Usage 是 Simulator / World Model；Planning 是它支持的下游用途。
- Vid2World 四维分类：Action-conditioned、Causal Rollout + Diffusion、Continuous Video Latents、Interactive Simulator。
- Context 压缩手算需包含一次 Context 成本和全部未来帧动态成本。
- 四维分类中 World Model 属于 Usage，不属于 Coupling。
- 英文连字符常用于前置复合修饰语，不代表新的模型分类维度。

历史复习：Binning 计算本次完整正确；π 系列关键词继续稳定；DreamZero Generation 与 Representation 经定向复测准确，继续间隔回访。

近期速查当前文件：`stage2/review/Stage2_近期知识速查_Day20-28.md`

Day 27 笔记：`stage2/review/Day27_学习笔记.md`

## 31. Day 28 学习结果

Day 28 主题：Baseline 复现决策。状态：基本过关。

已经掌握：

- 能区分 L0、L1、L2、L3，并理解当前目标应为 L1→L2。
- 能区分硬约束和评分指标，知道硬约束优先于加权分数。
- 能完成四候选加权评分并解释 DreamZero/iVideoGPT 同分时为何选择后者作备选。
- 已锁定 Cosmos Policy 主 baseline、LIBERO 环境和 iVideoGPT 备选。
- 能定义 L1 有效输出和 L2 固定评测协议。
- 能写出客观切换条件与明确不做的范围。
- 能计算多 seed 成功率，并理解完整配置是可复现性的组成部分。
- 经复测理解 action-free checkpoint 不能验收 action-conditioned rollout。

需要在后续学习开始前复习：

- L0–L3 要用验收证据描述，不能只背等级名称。
- L1 输出正确 shape 仍不够，还要排除 NaN/inf、全零、恒定、饱和和归一化错误。
- Vid2World 四维分类、Cosmos/DreamZero Generation 继续近期回访。
- 仓库状态会变化，执行前必须重新核对官方 README、checkpoint 与硬件要求。

主决策：Cosmos Policy LIBERO checkpoint，先云端 L1，再做单任务、三 seed、每 seed 十 episodes 的 L2。

备选决策：iVideoGPT 64×64 action-conditioned 下游 checkpoint；不使用 OXE action-free checkpoint代替动作条件实验。

新增决策卡：`stage2/review/Stage2_Baseline复现决策卡.md`

近期速查已扩展为：`stage2/review/Stage2_近期知识速查_Day20-28.md`

Day 28 笔记：`stage2/review/Day28_学习笔记.md`

## 32. Day 29 学习结果

Day 29 主题：把 Cosmos Policy baseline 变成可执行复现计划。状态：正文基本过关；学习者主动结束当天学习，最终综合自测未作答，不将其判为未过关。

已经掌握：

- 能划分本机代码/配置工作与云端 CUDA/LIBERO 工作。
- 理解 commit、官方文档、checkpoint、配置和 Dataset Statistics 必须匹配并冻结。
- 能准确说出环境烟雾测试的通过条件，以及它不能排除的问题。
- 能区分 L1-A 动作链路与 L1-B 完整 Action/Future/Value Quick Start。
- 理解 Dataset Statistics 错配会导致输入与动作尺度错误。
- 理解 CUDA 异步执行可能使计时只覆盖任务提交，需要同步后测量。
- 能区分感知错误、动作错误和闭环错误。
- 能完整写出全零 Action Chunk 的排错顺序，并理解一次只改一个变量。
- 已采用 L1 seed `42`、L2 seeds `[42,43,44]`。

需要在后续学习开始前复习：

- L0–L3 各自的可观察验收证据；Day 29 最终自测未完成。
- 输出数值正常但对不同 Observation 不敏感时，不能直接判 L1 可靠通过。
- Future image 与 Value 分别能提供什么诊断证据。
- Vid2World 四维分类以及 Cosmos/DreamZero 的 Generation 继续间隔复习。
- 执行前把排错时间上限和云端费用上限从 `TBD` 改为明确数字。

新增执行计划：`stage2/review/Stage2_Cosmos复现执行计划.md`

近期速查已扩展为：`stage2/review/Stage2_近期知识速查_Day20-29.md`

Day 29 笔记：`stage2/review/Day29_学习笔记.md`

## 33. Day 30 学习结果

Day 30 主题：第二阶段总复盘与研究判断。状态：9/10，Stage 2 通过。

已经掌握：

- 能解释从 Transformer、视频扩散、Action-Conditioned Prediction、Latent Action 到 WAM baseline 的完整因果链。
- 能闭卷说出 π 系列五个关键词，并区分 Binning、FAST、Flow 与 Future State。
- 能使用 `(Coupling, Generation, Representation, Usage)` 阅读和分类模型。
- 能区分 DiT 与 Scheduler、Latent Action 三阶段监督、Policy/World Model/Planner 职责。
- 能说明 Action Shuffle 如何验证动作条件是否被真正利用。
- 能结合硬件、代码、指标和 Stop Rule 选择 Cosmos Policy + LIBERO。
- 经补测能区分混合精度、梯度裁剪、Loss Scaling 与 DDP，并准确回答 DDP 同步梯度。
- 能解释 Model Exploitation，并设计单变量 Future Feature Loss 对照实验。

需要继续复习：

- Euler 更新不能只算 `步长 × 速度`，还要加到当前状态。
- World Model、Simulator 和完整控制型 WAM 的边界。
- Future Image 准但动作差的三类诊断：耦合、动作接口/对齐、未来可执行性；另查 loss 平衡。
- Observation 不敏感说明条件响应异常，不等同于已经证明动作—未来耦合失败。
- Planner 会通过 argmax 主动放大 World Model 的乐观误差。

下一阶段优先：先执行 Cosmos L1/L2，再做 `Action Loss` 对比 `Action Loss + Future Feature Loss` 的单变量小实验。

新增总复盘：`stage2/review/Stage2_第二阶段总复盘.md`

近期速查已扩展为：`stage2/review/Stage2_近期知识速查_Day20-30.md`

Day 30 笔记：`stage2/review/Day30_学习笔记.md`

## 34. 2026-12-15 间隔复习更新

学习者明确要求：一次可以问多题；已经证实掌握的内容不要反复考，只针对薄弱点补讲和复测。

本轮已过关，暂不重复考：DDP 的完整模型副本、micro-batch 与 global batch 计算、all-reduce 同步梯度及参数一致性、FP16/BF16 与 loss scaling 的基本区别、Scaling Law 的参数/数据/算力权衡、VAE 压缩与时空 patch 的区别、视频 token 数计算、DDPM 与 DiT 的分工、文本到视频的基本流水线、CausVid 与 Self-Forcing 的主要差别、Latent Action 三阶段及 latent code 不等于机器人动作、第三阶段沿用 backbone 但替换输出头、连续 flow 与 FAST token 的基本区别。

只需定点补充：Scheduler 更新的是当前带噪 latent，不是简单产生“下一步噪声”；Action Shuffle 还需固定观察、目标、随机性并比较不同动作的未来预测与真实结果；FAST 的 token 最终需解码回连续动作，训练常用 token 交叉熵；LIBERO 两个任务各 10/10 只支持该设置下的观测结果，不能外推为完整基准、泛化能力或物理理解。上述细节补清后再推进，不回头重复整套基础题。

后续补测：学习者已准确判断观察变化而动作不变只说明观察条件响应不足，不能直接证明动作—未来耦合失败；能解释 Planner 倾向选高分错误动作；也知道 Future Loss 消融需只改变 loss，其他条件固定。这三点不再重复考。经定点补讲，学习者又确认：控制型 WAM 不要求 Policy 和 World Model 必须联合训练，关键是动作后果预测实际参与选择与闭环；预测视频中夹爪合上但真实夹爪张开，先检查动作接口。这两点也不再重复考。Future Image 准但动作差的其他原因（耦合、时间对齐、未来可执行性）在新案例中再检查。

复现与视频补测：已准确区分 MuJoCo 是 Simulator、可滚动且受动作影响的学习型 World Model 也可充当 learned simulator；能算出 Euler 增量 `[0.2,-0.1]` 及更新状态 `[0.6,-0.3]`；知道 CogVideoX 可播放结果只证明本次推理链路跑通，不证明视频质量或泛化。这三项不再重复考。待补：L0/L1/L2/L3 四级证据完整映射；现有 Cosmos 两个任务各 10 次是 L2 小规模试验，尚未达到原计划的三 seed 固定评测，更不是 L3；Future Image 与 Value 都是模型预测，不是环境真实执行结果或真实成功率。

随后定点确认：仅有 `actions.npy` 而没有环境 rollout，学习者正确判为 L1；Future Image 和 Value 看起来好但真实 rollout 失败时，学习者正确以真实结果为准。复现等级及预测/真实证据边界已过关，不再重复考；后续只在新的失败诊断案例中应用这些概念。

失效分析补测：已能指出预测夹爪穿过桌面属于未来不可执行，并举出仿真到现实的接触摩擦与执行误差；这两项不再重复考。对不同动作预测同一未来，已能判断模型未利用动作，但尚需补出固定其他条件、只改变动作的验证设计。Planner 风险缓解把 Top-k/核采样误当作纠正错误评分；需补不确定性惩罚、动作约束或短时预测后重观察。Future-Loss 消融指标未答出；需补闭环成功率、动作误差、Future Feature 误差、显存和延迟，以及不同训练总 loss 不可直接比较。

进一步确认：学习者正确计算不确定性惩罚后的候选得分（A `0.65`、B `0.75`，选 B），也正确判断未来预测误差下降但任务成功率由 `7/10` 降至 `5/10` 时不能宣称控制改进，应检查动作误差。Planner 保守选择与 Future-Loss 的控制效果判断不再重复考；后续可进动作表示与训练目标。

动作表示补测：Binning `[-1,1]` 分 4 桶，宽度 `0.5`，动作 `0.25` 最终正确判为桶 2、中心 `0.25`；提醒 `2.5` 应向下取整为 2，而非四舍五入。能说出 FAST 的 DCT、量化、BPE、AR 主线以及离散化精度损失；这两部分核心不再重复考。需定点补 FAST 解码端的 BPE 展开、反量化、逆 DCT、反归一化；Flow 插值例中速度 `1.2` 正确，但 `z_t` 尚未算到数值 `-0.1`。连续方法无量化误差不等于绝对无误差。

定点复测已通过：`z_0=-0.2`、`a=0.6`、`t=0.5` 时正确算出 `z_t=0.2`、`v=0.8`；能解释 token ID 不能直接发给机器人，逆 DCT 将频率表示还原为时序动作。Binning、FAST 主线与 Flow 插值不再重复考。下一步仅检查 Future Loss 是否通过共享表示影响动作，以及实际实验设计。

综合实验设计末轮：学习者正确识别第 1 步未来与第 16 步真实画面比较是时间错位，也知道单 seed 的 `5/10` 到 `8/10` 不足以确认收益；这两点不再重复考。Future-Loss 梯度路径只答到“还需测试控制”，未明确指出若 Backbone 和 Action Head 均冻结、Future Loss 只更新独立 Future Head，直接动作预测参数与输出不会改变（除非未来预测在推理时另进入 Planner）。下次只针对这个梯度路径给一个代码/计算图小例子，不重复整套概念题。

## 35. 每日收尾模板

```text
完成情况：未过关 / 基本过关 / 稳固过关
掌握最好：
需要复习：
一句核心因果链：
明天开始前要默写：
```

生成的每日笔记应保留学习者原有正确直觉，同时提供术语准确的修正版，避免只留下标准答案而丢失真实学习轨迹。
