# Day 13 实验记录：Toy Joint WAM

## 带练记录（先填）

- 今天新用的 API：`torch.rand`、`torch.randperm`、`torch.equal`、`torch.roll`、`torch.optim.Adam`、`torch.no_grad`、`detach`
- 最高求助等级：`H2`
- 我做的单变量修改：分别修改 `lambda_future`，并单独设置是否打乱训练动作
- 修改前的预测：joint 的动作误差更低；打乱动作会增大误差；未来权重过大会使动作任务变差
- 实际结果：joint 与 action-only 的动作误差接近，打乱动作使测试误差大幅增加，未来权重过大也损害动作预测
- 明天要脱离完整答案重写的函数：`shuffle_actions`、`joint_losses`、`train_steps`


## 1. 完成情况

- 日期：2026-11-30
- 用时：未记录
- 测试结果：`5 / 5 passed`

## 2. 模型结构

用文字或 ASCII 图画出：输入、共享骨干、动作头、未来预测头。

```text
condition = [state, goal]                  (batch, 2)
              |
              v
        shared backbone                   (batch, hidden_dim)
          /           \
         v             v
   action_head     future_head
         |             |
predicted_action  predicted_next_state    (batch, 1), (batch, 1)
```

## 3. 实验前预测

- 我预测 joint 相比 action-only：joint 的动作误差更低
- 我预测 action shuffle 会：破坏状态与动作的映射，使动作误差变大
- 如果 `lambda_future` 特别大，我预测：模型更重视未来预测，动作任务可能变差

## 4. 对照结果

| 组别 | lambda_future | 是否打乱动作 | action loss | future loss | 观察 |
|---|---:|---|---:|---:|---|
| A：action-only | 0 | 否 | 0.000650 +/- 0.000180 | 0.241052 +/- 0.070287 | 动作很好，但未来头没有监督 |
| B：joint | 1 | 否 | 0.000695 +/- 0.000061 | 0.001078 +/- 0.000595 | 动作与 A 接近，同时学会未来预测 |
| C：joint-shuffled | 1 | 是 | 0.193305 +/- 0.043473 | 0.001168 +/- 0.000635 | 动作对应关系被破坏，动作泛化明显失败 |
| D：future-heavy | 100 | 否 | 0.001814 +/- 0.000314 | 0.001306 +/- 0.000525 | 未来权重过大，动作误差约为 joint 的 2.6 倍 |

## 5. 对照是否公平

除研究变量外，我保持相同的项目：

- [x] 数据
- [x] 初始化种子
- [x] 网络大小
- [x] 优化器和学习率
- [x] 训练步数

## 6. 我的结论

结果是否支持“未来预测能帮助动作表示”？只根据本实验能否下强结论？

> 

不能根据本实验断言“未来预测一定会降低动作误差”。joint 的动作误差与 action-only 很接近，甚至均值略高；明显收益是 joint 同时学会了未来预测。打乱动作后，动作误差大幅上升，说明正确的状态与动作对应关系很重要。

本 toy 中 future head 只读取 `[state, goal]`，不直接读取被打乱的动作，因此 joint-shuffled 仍可获得较小的 future loss。真实世界模型通常需要显式利用动作预测未来，不能把这个 toy 的结论直接推广过去。

## 7. 卡点与问题

> 主要卡点是区分 batch 维与动作特征维、理解损失字典要用 `losses["total"].backward()`，以及 `Adam` 类名需要大写。还要记住 `lambda_future=0` 时 future head 没有直接监督，因此 future loss 很大。
