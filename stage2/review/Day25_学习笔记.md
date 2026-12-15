# Day 25：OpenVLA、GR-2 与四种动作表征

> 完成日期：2026-11-06  
> 主题：比较逐维离散 Token、FAST、Flow Matching 和 Future-State / Latent-Frame 动作接口

## 1. 今日主线

今天比较四种动作表征：

| 表征 | 主要思想 | 优势 | 主要限制 |
|---|---|---|---|
| OpenVLA Binning | 每个动作维度独立切成离散 bin | 简单，复用 LLM 训练栈 | 量化误差、序列较长、忽略时间结构 |
| FAST | DCT 后量化，再用 BPE 压缩 | AR 接口、token 更短 | 仍有量化与 AR 错误 |
| Flow Matching | 从噪声经速度场积分得到连续 chunk | 连续、多模态、适合灵巧控制 | 多步积分带来计算和延迟 |
| Future-State mediated | 先预测未来状态，再转成真实动作 | 利用视频、跨 embodiment | 可达性、多解、动作对齐和误差链 |

结论：WAM 没有唯一最佳动作表示，现实系统常使用混合方案。

## 2. OpenVLA：逐维离散动作 Token

主线：

```text
image
→ DINOv2 + SigLIP visual encoder
→ projector
→ Llama 2 backbone
→ action tokens
→ continuous 7D action
```

每一维动作独立切成 256 个 bin：

\[
\Delta=\frac{a_{max}-a_{min}}{256}
\]

\[
k=\operatorname{clip}
\left(
\left\lfloor\frac{a-a_{min}}{\Delta}\right\rfloor,
0,255
\right)
\]

整数 \(k\) 再映射到 LLM 词表中的 action token，使用 next-token cross-entropy 训练。

### 手算一

范围为 \([-1,1]\)：

\[
\Delta=\frac2{256}=0.0078125
\]

当 \(a=0.25\)：

\[
k=\left\lfloor\frac{0.25+1}{0.0078125}\right\rfloor=160
\]

学习者计算正确。

### 手算二与纠错

范围为 \([-2,2]\)：

\[
\Delta=\frac4{256}=0.015625
\]

当 \(a=0\)：

\[
k=\left\lfloor\frac{2}{0.015625}\right\rfloor=128
\]

若按 bin 中心解码，最大量化误差约为：

\[
\frac\Delta2=0.0078125
\]

学习者第一次把 \(a=0\) 误认为第一个 bin，并把完整 bin 宽当成中心解码最大误差；讲解后已能答出 bin 128 和半个 bin。

### Quantile

使用 1%–99% quantile 可以忽略少量极端离群值，让大多数动作获得更细的有效分辨率。超出范围的动作再 clip 到边界 bin。

## 3. FAST：先利用时间结构，再 Tokenize

```text
action chunk
→ normalize
→ DCT
→ quantize frequency coefficients
→ low-frequency-first flatten
→ BPE
→ compressed action tokens
```

分工：

- DCT 利用动作在**时间维度**上的平滑性与相关性，把主要信息集中到低频。
- Quantization 把连续频率系数变成离散符号，并引入量化误差。
- BPE 利用离散符号组合的统计重复，合并常见模式，缩短 token 序列。

DCT 本身通常不会自动减少系数数量。真正的压缩链是：

```text
平滑轨迹
→ 高频系数很小
→ 量化后出现大量 0 或重复模式
→ BPE 合并
→ token 变短
```

学习者曾把“时间维度”口误为“视觉维度”，需要避免。

## 4. FAST 与 Flow Matching

FAST 的训练目标：

\[
\mathcal L_{AR}
=-\sum_i\log p(y_i^*\mid o,l,y_{<i}^*)
\]

即 next-token cross-entropy。

Flow 的路径和损失：

\[
A^\tau=\tau A+(1-\tau)\epsilon
\]

\[
\mathcal L_{flow}
=\left\|v_\theta(A^\tau,o,l,\tau)-(A-\epsilon)\right\|^2
\]

Flow 预测的是完整速度向量，不只是方向，还包括大小。

推理差异：

```text
FAST：
按顺序生成 L 个压缩动作 token

Flow：
每一步更新整个 action chunk
但需要进行 K 次速度预测和积分
```

不能仅凭“AR”或“Flow”名称判断延迟。还要比较 \(L\)、\(K\)、模型大小、单次前向成本、KV cache、条件特征复用和硬件实现。

Flow 没有 action-token 量化误差，但仍有速度预测误差、积分误差和分布外误差。

## 5. GR-2：视频预测先验与连续动作

### 阶段一：互联网视频预训练

```text
语言 + 视频历史
→ GPT-style video model
→ future visual tokens / frames
```

学习视觉知识、时间连续性和视觉 dynamics 先验。互联网视频缺少真实机器人动作标签，因此还不能直接提供硬件控制。

### 阶段二：机器人轨迹联合微调

```text
语言 + 观察历史 + 本体状态历史
→ 共享视频模型
├── Future Image Head
│   → future VQGAN tokens / frames
└── cVAE Action Head
    → continuous action trajectory
```

联合损失可抽象为：

\[
\mathcal L
=\lambda_f\mathcal L_{future}
+\lambda_a\mathcal L_{action}
\]

未来分支监督世界怎样变化，动作分支监督可执行连续动作。

### 耦合边界

共享 Backbone 和联合训练，不自动证明 Action Head 显式依赖生成的未来帧。需要消融：移除 future loss、破坏未来分支、比较纯动作基线，并观察控制性能变化。

若完整模型成功率 75%，移除未来 loss 后为 60%，这支持“未来预测监督有助于控制”，但不能证明模型掌握正确通用的物理规律，也不能证明推理时动作 Head 显式读取完整未来帧。未来 loss 可能主要改善共享视觉表征或提供正则化。

## 6. cVAE 与 Flow

```text
cVAE：
采样 latent z
→ Decoder 读取条件与 z
→ 通常一次生成连续 action trajectory

Flow：
采样动作噪声
→ 多次预测速度
→ 多步积分
→ 连续 action chunk
```

两者都能表达多种合理连续动作，但生成机制与延迟结构不同。

## 7. Future-State / Latent-Frame 接口

```text
当前观察 + 任务
→ Future-State Model
→ future image / latent / object flow / keypoints
→ Inverse Dynamics 或 Low-level Controller
→ 可执行机器人动作
```

未来状态比具体关节动作更容易跨 embodiment 共享，因为它描述较通用的世界或任务空间变化。每个机器人仍需自己的 Controller、动作空间映射、坐标和单位转换、安全约束。

风险：

- 视觉上合理的未来可能不可达；
- 同一未来状态对应多条动作路线；
- future state 没有天然的关节、力矩和硬件语义；
- 未来预测、inverse dynamics 和真实执行形成多级误差链；
- 多阶段推理增加延迟。

## 8. Cascaded 与 GR-2 双分支

```text
Cascaded：
预测 future state
→ future state 作为动作模块的显式输入
→ inverse dynamics / controller
→ 动作

GR-2：
共享表示
├── future image branch
└── continuous action branch
```

GR-2 中未来预测可以作为联合训练监督，并不要求先生成完整未来帧，再将其输入动作分支。

## 9. 混合 WAM

一个最小闭环：

```text
当前真实观察 o_t + 任务 l
→ 共享编码器 / World Model
→ 预测未来状态表示 z_(t+1:t+H)
→ 连续 Action Head（Flow 或 cVAE）
→ 可执行 action chunk
→ 只执行前 k 步
→ 读取新的真实观察 o_(t+k)
→ 重新预测未来与动作
→ 循环
```

未来世界适合用 video latent、token 或 feature 表达；真实动作适合用 Flow、cVAE 或高效 action tokenizer 表达。两类输出的语义、维度和硬件要求不同，没有必要强行使用同一种 token。

学习者在终测中未能立即补出“连续 Action Head”，此流程列为近期复习项。

## 10. 表征选择

```text
单卡、低成本开源 baseline
→ OpenVLA Binning

复用 LLM next-token scaling，并压缩长 chunk
→ FAST

高频连续灵巧控制，量化误差不可接受
→ Flow Matching

利用无动作视频和跨 embodiment 视觉变化先验
→ Future-State mediated

高性能 WAM
→ Future video latent / feature + 连续 Flow/cVAE Action Head
```

## 11. 历史复习

π 系列标准演进：

```text
π0：连续控制
→ π0-FAST：动作压缩
→ π0.5：开放泛化
→ π*0.6：经验改进
→ π0.7：策略引导
```

学习者仍会把“经验改进”说成“专家经验指导”，把“策略引导”说成“策略提高”。理解方向接近，但标准关键词尚不稳，继续近期复习。

Advantage 复习通过：

\[
V(s)=0.7,\quad Q(s,a_1)=0.9,\quad Q(s,a_2)=0.4
\]

\[
A_1=0.2,\qquad A_2=-0.3
\]

选择 \(a_1\)。失败数据在质量标记下告诉模型应避免什么，不等于模仿失败。

## 12. 五句总结

1. OpenVLA 将每个连续动作维度独立量化为 action token，容易复现，但有量化误差且没有利用 chunk 的时间结构。
2. FAST 先用 DCT 集中平滑轨迹的低频信息，再量化并用 BPE 压缩常见符号组合。
3. Flow Matching 直接学习连续速度场，适合灵巧、多模态 action chunk，但需要多步积分。
4. GR-2 通过视频预训练和机器人联合微调连接未来预测监督与连续动作，但强耦合仍需消融验证。
5. 高性能 WAM 常用未来 latent 表达世界、用 Flow/cVAE 表达真实动作，并依靠新观察形成闭环。

## 13. 当前薄弱点

### 近期复习

- Binning 中 bin index 与中心解码最大误差的计算。
- 混合 WAM 的完整闭环，尤其是 Future State 后接连续 Action Head。
- π 系列标准关键词：经验改进、策略引导。
- GR-2 中“联合训练”与“动作真正依赖未来预测”不是同一件事。
- DCT 利用时间维度的平滑性；Flow 的损失是速度向量 MSE。

### 已掌握，转为间隔复习

- FAST、Flow、Future-State 三类需求选择。
- cVAE 与 Flow 的生成方式区别。
- Advantage 计算和失败数据的作用。

## 14. 今日结论

完成情况：**基本过关**  
掌握最好：四类表示的适用场景、FAST、Future-State 跨 embodiment 价值。  
需要复习：Binning 细节、混合 WAM 闭环、π 系列标准关键词。  
一句核心因果链：**动作接口需求不同 → 选择 Binning、FAST、Flow 或 Future State → 世界与动作采用合适的不同表示 → 执行后用真实观察闭环纠偏。**
