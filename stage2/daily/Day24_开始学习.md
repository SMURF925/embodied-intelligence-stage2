# Day 24：π 系列时间线——从通用控制到可引导与经验学习

> 今日目标：理解 π0、π0-FAST、π0.5、π*0.6、π0.7 分别解决什么问题，并避免把它们误解成只改了数字的软件版本。

## 1. 今天要回答的问题

```text
π0 的核心突破是什么？
π0-FAST 为什么训练更快？
π0.5 怎样获得 open-world generalization？
π*0.6 怎样从部署经验和纠正中学习？
π0.7 为什么与 WAM / world-aware policy 有联系？
```

## 2. 今日资料

- π0：https://arxiv.org/abs/2410.24164
- FAST：https://www.pi.website/research/fast
- π0.5：https://www.pi.website/blog/pi05
- π*0.6：https://arxiv.org/abs/2511.14759
- π*0.6 官方介绍：https://www.pi.website/blog/pistar06
- π0.7：https://arxiv.org/abs/2604.15483
- π0.7 官方介绍：https://www.pi.website/blog/pi07

## 3. 时间线总览

| 模型 | 主要问题 | 核心方法 | 动作输出 |
|---|---|---|---|
| π0 | 通用、高频、灵巧控制 | VLM + flow matching action expert | 连续 action chunk |
| π0-FAST | Flow 训练慢，AR 动作 token 粗糙 | DCT + quantization + BPE | AR compressed action tokens |
| π0.5 | 新环境、长任务与语义泛化 | 异构数据 co-training，高层子任务 + 低层动作 | 文本高层动作 + continuous flow |
| π*0.6 | 从部署成功、失败与专家纠正中提升 | RECAP、offline/on-policy RL、advantage conditioning | 经 RL 改进的动作策略 |
| π0.7 | 零样本、组合泛化与策略可引导 | diverse context conditioning | 受策略上下文引导的动作 |

## 4. 每一代真正增加了什么

### 4.1 π0：连续灵巧控制底座

```text
Internet-pretrained VLM
+ cross-embodiment robot data
+ flow matching action expert
-> generalist continuous action policy
```

关键词：continuous action chunk、dexterity、cross-embodiment、pretrain/post-train。

### 4.2 π0-FAST：让动作更像语言 token

```text
normalized action chunk
-> DCT 变到频域
-> quantize
-> 低频优先 flatten
-> BPE 压缩
-> action tokens
```

DCT 把平滑动作的大部分信息集中到低频系数，BPE 再合并常见系数组合。它保留 AR next-token 训练的简单性，同时比逐维 binning 更适合高频动作。

### 4.3 π0.5：异构数据共同训练

π0.5 混合：

- 多机器人、多环境动作数据；
- Web 图文与视觉语言任务；
- object detection 等多模态标注；
- 高层 subtask commands；
- 人类逐步语言指导。

推理时可先输出语言形式的高层 subtask，再由 flow action expert 生成低层连续 action chunk。

### 4.4 π*0.6：从经验和纠正中学习

RECAP 利用 demonstrations、on-policy autonomous rollouts 和 expert interventions，并通过 advantage conditioning 区分更好与更差的行为。

优势函数直觉：

\[
A(s,a)=Q(s,a)-V(s)
\]

步骤：

1. `Q(s,a)`：在状态 `s` 做动作 `a` 后的预期回报。
2. `V(s)`：状态 `s` 下通常能达到的回报基线。
3. `A>0`：该动作比基线更好；`A<0`：比基线更差。
4. Policy 用这种质量信息学习偏向更成功、更高效的行为。

星号提醒我们：这里强调的是经经验/RL 改进的策略，不只是普通监督预训练版本。

### 4.5 π0.7：Diverse Context Conditioning

π0.7 的 prompt 不只有语言任务，还可包含：

- strategy / manner context；
- task performance metadata；
- subgoal images；
- demonstrations、失败或次优数据；
- non-robot data。

这些上下文让同一个 generalist policy 可以被引导采用不同策略，并增强组合泛化与跨 embodiment 泛化。

## 5. 与 WAM 的关系

需要精确表达：π 系列主要是 VLA Policy 路线，不应全部直接叫显式 WAM。

```text
π0 / π0-FAST：重点是动作生成接口。
π0.5：加入高层语义分解和更广泛数据知识。
π*0.6：利用执行经验、成败与纠正改进 Policy。
π0.7：用 subgoal images、performance metadata 和 strategy context 引导动作。
```

π0.7 更接近 world-model-aware / WAM-adjacent policy，因为“未来子目标与执行质量”进入策略条件；但它不等于显式联合生成未来视频和动作的 Joint WAM。

## 6. 2 小时安排

### 0-35 分钟：读五个摘要/官方介绍

每个模型只摘三项：新数据、新训练目标、新能力。

### 35-65 分钟：闭卷画时间线

禁止只写“更强”，必须写清它解决了前一阶段的什么限制。

### 65-90 分钟：理解 π*0.6

用一个机器人失败后专家接管的例子解释 demonstration、on-policy data、intervention 和 advantage。

### 90-110 分钟：判断 WAM 关系

分别判断五个模型是普通 VLA、WAM-adjacent 还是显式 WAM，并给出证据。

### 110-120 分钟：历史复习

复述 π0 flow matching 的训练路径和推理路径。

## 7. 今日输出物

### 7.1 时间线表

| 模型 | 新增数据 | 新增目标/机制 | 新能力 | 与 WAM 的关系 |
|---|---|---|---|---|
| π0 |  |  |  |  |
| π0-FAST |  |  |  |  |
| π0.5 |  |  |  |  |
| π*0.6 |  |  |  |  |
| π0.7 |  |  |  |  |

### 7.2 一句话演进

```text
π0 -> π0-FAST -> π0.5 -> π*0.6 -> π0.7
=
```

## 8. 今日自测

1. π0-FAST 与 π0 的主要差别是 backbone 还是动作表示？
2. π0.5 为什么同时需要高层文本和低层连续动作？
3. `A(s,a)>0` 表示什么？
4. π*0.6 使用失败数据为什么不等于模仿失败？
5. π0.7 为什么与 WAM 有联系，但不能直接等同于 Joint WAM？

## 9. 过关标准

- 能按问题、方法、数据、能力复述五个节点。
- 能解释 FAST、co-training、RECAP 和 diverse context conditioning。
- 能逐步解释 advantage 公式。
- 能准确描述 π0.7 与 WAM 的关系边界。

