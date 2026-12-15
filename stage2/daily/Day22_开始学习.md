# Day 22：四条 WAM 路线对比与复现判断

> 今日目标：从“会分类”进到“会选路线”，比较四条 WAM 路线的误差来源、延迟、数据要求、可解释性和小算力复现难度。

## 1. 今天要回答的问题

```text
哪条路线最容易复用预训练视频模型？
哪条路线最容易形成低延迟 Policy？
误差会在哪些接口累积？
如果只有单卡和有限机器人数据，应先复现什么？
```

## 2. 今日资料

- Awesome-WAM taxonomy：https://github.com/OpenMOSS/Awesome-WAM
- WAM 路线梳理：https://song2yu.github.io/world-model-vla/world-action-model.html
- Day 21：`stage2/daily/Day21_开始学习.md`

## 3. 四路线参考对比

| 路线 | 核心思想 | 优点 | 主要风险 | 小算力复现 |
|---|---|---|---|---|
| Cascaded | 先生成未来/子目标，再转动作 | 模块清晰，可复用视频模型 | 不可达未来、inverse dynamics 多解、误差传递 | 中等 |
| Joint Diffusion | 联合去噪未来状态与连续动作 | 动作—后果对齐直接，连续动作强 | 训练成本高、损失平衡、闭环延迟 | 较难 |
| AR Action WM | 将图像/语言/动作纳入序列生成 | 训练范式统一，容易 scaling | tokenization、量化误差、自回归累积 | 中等 |
| WM-Augmented VLA | Policy 负责实时控制，WM 负责监督/规划/评估 | 可与现有 VLA 组合，部署灵活 | model bias 可能误导 Policy，系统复杂 | 较容易从最小实验开始 |

## 4. 各路线的误差链

### 4.1 Cascaded

```text
未来生成误差
-> 子目标不可达或不准确
-> inverse dynamics 转换误差
-> 真实执行偏差
```

可以用近似记忆：

\[
E_{total}\approx E_{future}+E_{inverse}+E_{execution}
\]

它不是严格等式，只是提醒你误差来自多个接口，且可能相互放大。

### 4.2 Joint Diffusion

联合损失常写成：

\[
\mathcal L=\lambda_s\mathcal L_{state}+\lambda_a\mathcal L_{action}
\]

若 `lambda_s` 过大，模型可能视频很好但动作差；若 `lambda_a` 过大，世界预测可能退化成无用辅助任务。

### 4.3 Autoregressive

序列概率分解为：

\[
p(y_{1:N}\mid x)=\prod_{i=1}^{N}p(y_i\mid x,y_{<i})
\]

每一步依赖此前生成结果，因此早期 token 错误可能改变后续条件。Action chunk 越长，序列长度和累计风险通常越高。

### 4.4 World-Model-Augmented

若 Planner 按模型预测值选动作：

\[
a^*=\arg\max_a \hat V_{WM}(h,a)
\]

当 `V_hat` 有系统偏差时，Planner 可能主动利用模型漏洞，选择模型高估、现实中失败的动作。这就是 model exploitation / model bias 风险。

## 5. 推理延迟的直觉

```text
Cascaded：未来生成 + 动作转换，通常至少两阶段。
Joint Diffusion：每次 action chunk 需要多步去噪。
AR：逐 token 解码，但可使用 KV cache。
WM-Augmented：若 WM 只在训练使用，部署时可接近原 VLA 延迟；若在线搜索，成本会上升。
```

判断延迟不能只看 backbone，还要看：生成步数、token 数、候选动作数、预测 horizon、是否在线 rollout。

## 6. 加权决策表

设路线在第 `j` 个指标上的评分为 `r_j`，你的重要性权重为 `w_j`：

\[
S=\sum_j w_jr_j,\qquad \sum_jw_j=1
\]

步骤：

1. 先确定指标，例如算力、代码成熟度、WAM 相关度、闭环速度。
2. 权重总和设为 1。
3. 每条路线按 1-5 分评分。
4. 分别乘权重并求和。
5. 最高分只是候选，还要检查是否存在硬约束，例如没有对应数据或硬件。

## 7. 2 小时安排

### 0-30 分钟：闭卷填写四路线表

先写核心思想、主要风险，再对照参考表。

### 30-60 分钟：画误差链

每条路线至少写出三个可能失败的环节。

### 60-90 分钟：定义自己的权重

建议从以下指标中选 5 个：单卡可行性、代码完整度、数据可得性、闭环延迟、WAM 主线相关度、可诊断性。

### 90-110 分钟：做一次评分

为四条路线计算总分，并写出最高分路线仍有哪些硬风险。

### 110-120 分钟：历史复习

解释 LAPA 三阶段的监督目标变化。

## 8. 今日输出物

### 8.1 路线决策表

| 路线 | 算力 | 数据 | 代码 | 延迟 | WAM 相关度 | 总分 |
|---|---:|---:|---:|---:|---:|---:|
| Cascaded |  |  |  |  |  |  |
| Joint Diffusion |  |  |  |  |  |  |
| AR Action WM |  |  |  |  |  |  |
| WM-Augmented VLA |  |  |  |  |  |  |

### 8.2 当前初选

```text
我当前最想复现的路线：
选择原因：
最大硬约束：
可以先做的最小实验：
```

## 9. 今日自测

1. Cascaded 的两个主要接口误差是什么？
2. Joint loss 为什么需要平衡？
3. AR 的误差为何会沿序列传播？
4. World Model bias 为什么可能被 Planner 放大？
5. 在线使用 WM 与只在训练使用 WM 的延迟有何不同？

## 10. 过关标准

- 能从误差、延迟、数据和算力比较四条路线。
- 能完成一张带权重的决策表。
- 能提出一个与自身算力匹配的最小实验。
- 不用“效果最好”代替具体取舍。

