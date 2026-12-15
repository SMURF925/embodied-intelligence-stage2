# Day 20：WAM 综述 1，定义与问题版图

> 今日目标：建立 World Action Model 的严格工作定义，分清 WAM、World Model、VLA、Policy 与 Simulator，并初步认识 Cascaded 和 Joint 两大路线。

## 1. 今天要回答的问题

```text
WAM 比普通 VLA 多建模了什么？
WAM 比普通 World Model 多输出或连接了什么？
“联合未来状态与动作”在概率上是什么意思？
Cascaded WAM 与 Joint WAM 的基本差别是什么？
```

## 2. 今日资料

- WAM 综述：https://arxiv.org/abs/2605.12090
- Awesome-WAM：https://github.com/OpenMOSS/Awesome-WAM
- Awesome-WAM 在线浏览：https://openmoss.ai/Awesome-WAM/
- 第二份综述预习：https://ntumars.github.io/wm-robot-survey/
- 路线梳理预习：https://song2yu.github.io/world-model-vla/world-action-model.html

今天只读第一篇综述的摘要、定义、总图和 taxonomy。Day 21 再深入具体路线。

## 3. 从 VLA 与 World Model 出发

典型反应式 VLA：

\[
\pi(a_t\mid o_{\le t},l)
\]

含义：根据观察历史和语言任务，直接预测下一动作。

动作条件 World Model：

\[
p(s_{t+1}\mid s_{\le t},a_t)
\]

含义：给定状态和假设动作，预测下一状态。

WAM 的工作定义可以写成对未来状态与动作的联合建模：

\[
p(s_{t+1:t+H},a_{t:t+H}\mid h_t,l)
\]

其中：

- `h_t`：当前可用的观察或状态历史；
- `l`：语言任务或目标；
- `a_(t:t+H)`：未来动作序列；
- `s_(t+1:t+H)`：这些动作关联的未来状态；
- `H`：规划或预测视野长度。

核心不只是“同时输出两个张量”，而是动作生成受到未来世界变化的学习信号约束，状态预测也与动作选择相联系。

## 4. 联合分布的逐步分解

概念上可以按乘法法则分解：

\[
p(s',a\mid h,l)=p(a\mid h,l)\,p(s'\mid h,l,a)
\]

逐步理解：

1. `p(a|h,l)`：在当前历史和任务下提出动作，类似 Policy/VLA。
2. `p(s'|h,l,a)`：预测该动作会造成什么未来，类似 action-conditioned world model。
3. 两项相乘表示同时关心“做什么”和“做了之后怎样”。

也可以反向分解：

\[
p(s',a\mid h,l)=p(s'\mid h,l)\,p(a\mid h,l,s')
\]

这对应先设想目标未来或子目标，再生成到达该未来的动作。不同分解方式会引出不同 WAM 架构。

注意：概率上的联合建模不要求所有系统必须使用一个网络一次性输出全部内容；级联系统也可以表达相关联合关系。

## 5. 五个概念的边界

| 概念 | 核心输入输出 | 核心问题 |
|---|---|---|
| Policy | 观察/目标 -> 动作 | 现在该做什么？ |
| VLA | 视觉+语言 -> 动作 | 根据视觉和指令该做什么？ |
| World Model | 状态+动作 -> 未来状态 | 做了以后世界会怎样？ |
| Simulator | 给定规则、状态和输入执行环境演化 | 环境如何运行并返回结果？ |
| WAM | 联结未来状态预测与动作生成/选择 | 哪个动作会产生怎样的未来，并应选哪个？ |

`Simulator` 可以是人工物理引擎，也可以含学习模型；`World Model` 通常强调 agent 内部或学习得到的预测模型。二者有重叠，但不应完全同义。

## 6. 两大 WAM 路线预览

### 6.1 Cascaded WAM

```text
当前观察和任务
-> 生成未来视频 / 子目标
-> inverse dynamics 或 policy
-> 真实动作
```

优点：模块清晰，容易复用视频模型。

风险：未来看起来合理不等于动作可执行；两阶段误差可能叠加。

### 6.2 Joint WAM

```text
共享或耦合的模型
-> 联合生成/预测未来状态与动作
```

优点：世界预测和动作生成可以更直接对齐。

风险：训练成本、推理延迟、数据同步和损失平衡更难。

Day 21-22 会继续拆成 autoregressive、diffusion 以及 world-model-augmented VLA 等具体路线。

## 7. 2 小时安排

### 0-25 分钟：读综述摘要和定义

圈出 `predictive state modeling`、`action generation`、`joint distribution` 三个关键词。

### 25-55 分钟：逐式解释三个概率模型

分别写出 VLA、World Model、WAM 的条件、预测对象和用途。

### 55-80 分钟：概念辨析

不用“更高级”“更智能”这类模糊词，完成五概念对比表。

### 80-105 分钟：Cascaded 与 Joint

各画一张数据流，并为每条路线写一个优点、两个风险。

### 105-120 分钟：跨日复习

回答：LAPA 的三阶段是什么？latent action 为什么不自动可执行？Policy、WAM、Planner 如何分工？

## 8. 今日输出物

### 8.1 五概念对比

| 概念 | 输入 | 输出 | 是否显式预测未来 | 是否直接给动作 |
|---|---|---|---|---|
| Policy |  |  |  |  |
| VLA |  |  |  |  |
| World Model |  |  |  |  |
| Simulator |  |  |  |  |
| WAM |  |  |  |  |

### 8.2 两条路线图

```text
Cascaded：

Joint：
```

### 8.3 150 字定义

```text
我对 WAM 的定义：
```

必须出现：未来状态、动作、联合关系、动作后果、具身控制。

## 9. 今日自测

1. 反应式 VLA 的主要缺口是什么？
2. `p(s',a|h,l)` 可以怎样分解？每一项各代表什么？
3. WAM 是否必须由单个网络同时输出视频和动作？为什么？
4. World Model 与 Simulator 有何区别和重叠？
5. Cascaded 与 Joint 的主要权衡是什么？

## 10. 过关标准

- 能写出并逐项解释 VLA、World Model、WAM 三个公式。
- 能用输入输出分清五个相关概念。
- 能画出 Cascaded 和 Joint 两条基本路线。
- 不把 WAM 简化成“会生成未来视频的 VLA”。

