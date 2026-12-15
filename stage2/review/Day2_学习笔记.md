# Day 2：CS336 Transformer 总览学习笔记

> 学习日期：2026-09-09  
> 主题：Transformer block 的输入输出，以及 Attention、MLP、Residual、LayerNorm 的分工

## 1. 今天的目标

- 理解 Transformer 实际处理的是 token embedding，而不是原始文字、图像或动作。
- 理解 Attention、MLP、Residual connection 和 LayerNorm 的作用。
- 理解 Transformer 为什么适合作为 VLA / WAM 的 backbone。

## 2. 两条输入流程

### 2.1 文本进入 Transformer

```mermaid
flowchart LR
    A["原始文本"] --> B["Tokenizer<br/>切分 token"]
    B --> C["Token IDs<br/>离散编号"]
    C --> D["Embedding<br/>编号变成向量"]
    D --> E["加入位置信息"]
    E --> F["Transformer<br/>混合上下文"]
    F --> G["Next-token logits"]
    G --> H["下一个文本 token"]
```

我的理解：原始文本的格式和表示方式不适合直接交给 Transformer。文本需要经过 tokenizer 和 embedding，变成 Transformer 可以计算的向量序列。

### 2.2 VLA / WAM 多模态输入进入 Transformer

```mermaid
flowchart LR
    A["图像或视频"] --> A1["视觉编码器<br/>视觉 embeddings"]
    B["语言指令"] --> B1["Tokenizer + Embedding<br/>语言 embeddings"]
    C["机器人本体状态"] --> C1["状态编码器<br/>状态 embeddings"]
    D["历史动作（可选）"] --> D1["动作编码器<br/>动作 embeddings"]

    A1 --> E["加入位置、时间和模态信息"]
    B1 --> E
    C1 --> E
    D1 --> E

    E --> F["多模态 token 序列"]
    F --> G["Transformer<br/>跨模态融合"]
    G --> H["动作头<br/>输出机器人动作"]
    G --> I["世界预测头<br/>输出未来状态或视频"]
    G --> J["可选 value / reward 头<br/>评估动作后果"]
```

我的理解：文本、环境信息和机器人本体状态分别经过编码，形成统一可处理的 embeddings。Transformer 可以融合这些信息；VLA 主要输出动作，WAM 还强调动作与未来世界变化之间的关系。

## 3. Transformer block

```mermaid
flowchart TD
    X0["输入 x₀"]
    X0 --> LN1["LayerNorm<br/>稳定输入数值"]
    LN1 --> ATT["Attention<br/>token 之间交换信息"]
    ATT --> ADD1["残差相加"]
    X0 -->|"保留原表示"| ADD1
    ADD1 --> X1["更新表示 x₁"]
    X1 --> LN2["LayerNorm<br/>再次稳定数值"]
    LN2 --> MLP["MLP<br/>逐 token 非线性加工"]
    MLP --> ADD2["残差相加"]
    X1 -->|"保留原表示"| ADD2
    ADD2 --> X2["输出 x₂"]
```

常见的 pre-norm 形式：

```text
x1 = x0 + Attention(LayerNorm(x0))
x2 = x1 + MLP(LayerNorm(x1))
```

## 4. 四个模块的分工

| 模块 | 我的理解 | 它解决的问题 | 和 VLA / WAM 的关系 |
|---|---|---|---|
| Attention | 让每个 token 根据任务从其他 token 收集相关信息 | 不同 token 需要交换信息，而且重要性不同 | 建立语言、视觉、状态和动作 token 之间的关系 |
| MLP | 对每个 token 已收集的信息做非线性加工 | 仅仅汇总信息还不够，需要形成更有用的内部表示 | 加工融合后的多模态表示，为动作或未来预测服务 |
| Residual | 保留原表示，同时加入当前层学到的增量 | 深层网络不必在每一层重新构造全部信息 | 帮助深层 VLA / WAM 传递信息和训练信号 |
| LayerNorm | 稳定每个 token 隐藏表示的数值分布 | 多层计算后激活值尺度可能波动，导致优化困难 | 让大型多模态 Transformer 的训练更稳定 |

需要特别区分：Attention 负责 token 之间的信息混合；MLP 分别处理每个 token，不在这一步直接从其他 token 读取信息。

## 5. Q、K、V 与 Attention 公式

```text
Q：我想寻找什么信息。
K：我有什么信息能与你匹配。
V：如果我们匹配，我能提供什么实际内容。
```

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

逐步解释：

1. 每个 token 经过不同线性变换，得到 Q、K、V。
2. `QK^T` 计算当前查询与其他 token 的匹配分数。
3. 除以 `sqrt(d_k)`，避免维度较大时分数过于极端。
4. softmax 把分数变成注意力权重。
5. 使用权重对 V 加权求和，得到当前 token 汇总后的新信息。

VLA 示例：在“把蓝色杯子放到红色方块旁边”中，“放”需要关注蓝色杯子以确定操作对象；“旁边”需要关注红色方块以确定空间参照；语言中的物体 token 还需要关注相应的视觉区域。

## 6. Residual 与 LayerNorm

Residual 的核心形式：

```text
x_new = x + F(x)
```

我的理解：Residual 像保留“原始文件”并添加增量修改。如果当前层没有学到有用信息，只要 `F(x)` 接近 0，输出就可以近似保留原表示。它还提供更直接的信息和梯度传递路径，使深层网络更容易优化，但不保证每一层绝对不会使结果变差。

LayerNorm 的直觉公式：

```text
norm(x) = (x - mean(x)) / sqrt(var(x) + eps)
```

它稳定的是当前层的激活值或隐藏表示，而不是模型参数本身。`eps` 用来避免方差为 0 或很小时除法不稳定。LayerNorm 主要改善训练稳定性，而不是直接承担信息建模；它可能通过改善优化间接提高最终性能。

## 7. 今日自测修正版

1. Attention 能关联语言和图像，是因为不同模态先被编码成 embeddings；Q 与 K 的匹配产生动态权重，再根据权重汇总 V，从而让语言 token 关注相关图像区域。
2. Attention 负责不同 token 之间的信息交换，MLP 负责对每个 token 汇总后的信息进行非线性加工，形成更有用的内部表示。
3. 去掉 residual 后，每层必须直接重写表示，原信息和梯度缺少直接传递路径；网络越深越难优化，可能出现训练退化或重要信息丢失。
4. LayerNorm 主要让训练更稳定。它稳定的是中间激活值或隐藏表示的中心和尺度，不是直接限制模型参数。
5. Transformer 能扩展到 VLA / WAM，是因为不同模态都可以编码成 embeddings，Attention 可以动态建立跨模态和跨时间关系，输出端还可以连接动作、未来状态和 value 等不同预测头。

## 8. 今日 5 句话

1. Transformer 的输入不是原始文字、图像或动作，而是经过编码并加入位置、时间或模态信息的 token embeddings。
2. Attention 通过 Q 和 K 计算相关性，再对 V 加权汇总，让不同 token 按任务需要交换信息。
3. MLP 不负责在 token 之间收集信息，而是逐 token 对 Attention 汇总后的表示进行非线性加工。
4. Residual 保留原表示并加入增量修改，LayerNorm 稳定隐藏表示的数值分布，二者共同帮助深层 Transformer 优化。
5. Transformer 能成为 VLA / WAM 的 backbone，是因为它能统一融合视觉、语言、状态、动作和时间 token，并支持动作、未来状态及 value 等输出。

## 9. 需要复习的薄弱点

### 9.1 Residual 的训练作用

当前回答停留在“训练不稳定、性能下降”。需要补牢的因果链是：

```text
去掉 residual
→ 每层必须直接重写表示
→ 原信息和梯度没有快捷路径
→ 网络越深越难优化
→ 可能出现训练退化或信息丢失
```

### 9.2 LayerNorm 稳定的对象

不要说“稳定内部参数的范围”。更准确的是：

```text
LayerNorm 稳定每个 token 的隐藏表示或激活值的中心与尺度。
```

参数是训练中被优化的权重；激活值是输入经过网络计算后产生的中间数值，二者需要区分。

### 9.3 Transformer 适合 VLA / WAM 的完整原因

“不同数据都能编码成 token”只是第一步，还要记住另外两点：

- Attention 能建立视觉、语言、机器人状态、动作和时间之间的动态关系。
- 同一个 backbone 后可以连接动作头、未来状态头和 value 头，支持控制与世界预测。

## 10. 过关判断

Day 2 基本过关。已经掌握 token embedding、Q/K/V、Attention 与 MLP 的核心分工；下一步重点复习 Residual 的梯度快捷路径、LayerNorm 稳定的是激活值，以及 WAM 不只是“把多模态数据 token 化”，还要建模动作与未来世界变化的关系。
