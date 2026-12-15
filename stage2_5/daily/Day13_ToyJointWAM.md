# Day 13：Toy Joint WAM——动作与未来联合学习

> 预计用时：2 小时
>
> 今天做一个最小 Joint World-Action Model：同一个骨干网络，同时预测动作和下一状态。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 13`，先看随机数据、`randperm`、MSE 与一次完整 optimizer step。

## 0. 学习入口

1. 阅读第 1～4 节。
2. 运行 API warm-up，再逐个完成 `stage2_5/labs/day13_joint_wam.py` 中的 `TODO`。
3. 运行：

```bash
python -m pytest stage2_5/tests/test_day13_joint_wam.py -q
python -m stage2_5.labs.day13_joint_wam
```

4. 填写 `stage2_5/review/Day13_实验记录.md`。

## 1. 数据是什么

我们制造一个非常简单的一维世界：

```text
state       = 当前位置
goal        = 目标位置
action      = 朝目标移动的控制量
next_state  = state + action
```

模型输入：

```text
condition = [state, goal]
```

模型输出两个结果：

```text
predicted_action      预测应该怎么动
predicted_next_state  预测动完以后会到哪里
```

## 2. 为什么要联合预测

仅学习动作模仿：

```text
action_loss = mean((predicted_action - action) ** 2)
```

加入世界预测：

```text
future_loss = mean((predicted_next_state - next_state) ** 2)
total_loss  = action_loss + lambda_future * future_loss
```

`lambda_future` 决定未来预测任务在总损失中的分量。

直觉是：只背动作可能学到表面相关；同时解释动作造成的未来变化，会迫使共享表示包含更多动力学信息。但这不是自动保证，仍需通过对照实验验证。

## 3. 动作打乱对照

把一个 batch 内的 action 随机重排：

```text
原数据：(state_i, action_i, next_state_i)
打乱后：(state_i, action_j, next_state_i)
```

动作数值的整体分布没变，但动作与状态、未来的对应关系被破坏。如果性能明显下降，说明这种对应关系确实提供了信息。

注意：固定随机种子，并确认排列不是原顺序，否则对照可能无效。

## 4. 四组实验

使用相同数据、网络宽度、训练步数和随机种子：

| 组别 | 动作损失 | 未来损失 | 是否打乱动作 |
|---|---|---|---|
| A：action-only | 是 | 否 | 否 |
| B：joint | 是 | 是 | 否 |
| C：joint-shuffled | 是 | 是 | 是 |
| D：future-only/消融 | 否或低权重 | 是 | 否 |

重点不是追求某个固定数字，而是先预测趋势，再看结果是否支持你的解释。

## 5. 验收标准

- [ ] 能画出共享骨干和两个预测头。
- [ ] 能解释 `lambda_future` 太小或太大分别可能怎样。
- [ ] 能说明动作打乱实验控制了什么变量。
- [ ] 自动测试全部通过。
- [ ] 至少跑 A、B、C 三组并填写表格。

## 6. 与具身智能的关系

机器人策略不仅要知道“专家做了什么”，还希望理解“动作如何改变环境”。Day 13 是后续世界模型、规划和闭环控制的最小练习，不代表真实系统只需要一个简单 MLP。
