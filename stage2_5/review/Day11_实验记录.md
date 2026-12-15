# Stage 2.5 Day 11 实验记录

## 带练记录（先填）

- 今天新用的 API：`one_hot`、`cross_entropy`、`zero_grad/backward/step`、`state_dict/load_state_dict`、`deepcopy`、`no_grad`
- 最高求助等级：`H3`（核心 TODO 按 H1/H2 完成，对照实验脚本由 AI 补全）
- 我做的单变量修改：保持数据、模型、优化器和 seed 不变，只把 action 训练步数从 20 改为 1。
- 修改前的预测：少量 action 数据下 pretrained 应更好，随着 action 数据增加，与 direct 的差距应缩小。
- 实际结果：20 步时 direct/pretrained 在 16/32/64 条数据上均为 100%，出现天花板效应；1 步时 direct 为 25.58%±2.64%，pretrained 为 19.98%±20.70%，没有观察到预训优势。
- 明天要脱离完整答案重写的函数：`classification_step`，并口述为什么只复制 backbone。


> 完成日期：2026-11-27

## 三阶段

| 阶段 | 输入 | 监督 | 输出 | 数据量 |
|---|---|---|---|---:|
| 1 | `obs_t, obs_t+1` | 视觉变化，无真实 action 标签 | latent code 伪标签 | Day10: 400 transitions |
| 2 | `obs_t, language` | 阶段1产生的 latent code | latent logits | 1200 |
| 3 | `obs_t, language` | 真实 action | action logits | 16 / 32 / 64 |

## 对照

| action samples | seed | direct accuracy | pretrained accuracy |
|---:|---:|---:|---:|
| 16 | 11,23,37,53,71 | 100.00% | 100.00% |
| 32 | 11,23,37,53,71 | 100.00% | 100.00% |
| 64 | 11,23,37,53,71 | 100.00% | 100.00% |

```text
pytest：5 passed
mean/std：20 步主实验均为 1.0000 ± 0.0000；1 步诊断 direct=0.2558 ± 0.0264，pretrained=0.1998 ± 0.2070
checkpoints：stage1_latent_codes.pt、stage2_pretrained.pt、stage3_direct_{16,32,64}.pt、stage3_pretrained_{16,32,64}.pt
```

## 结论

能支持：三阶段数据流和训练代码能跑通；阶段2可学会 latent 伪标签；只复制 backbone 后数值相同但存储独立；阶段3仍必须用真实 action 标签完成对齐。

不能支持：当前实验不能证明 latent 预训提高样本效率，也不能外推到复杂视觉、真实语言或机器人控制。language one-hot 几乎直接给出 action，任务过于简单，20 步时存在天花板效应。

失败样例：1 步诊断中 seed=11 的 pretrained 准确率为 0%；一条样本的 language/action 为 1，但预测为 3。这说明 latent code 编号与真实 action 编号不同，新的 action head 和 backbone 需要足够的对齐训练；预训不会自动变成可执行动作。
