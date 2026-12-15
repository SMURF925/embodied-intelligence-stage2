# Stage 2.5 Day 11：LAPA 三阶段小实验

> Day 10 得到了无动作标签的 latent code。Day 11 用它做伪标签预训练，再用少量真实动作标签对齐。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 11`，先看参数复制、`state_dict` 与 `no_grad`，再做三阶段训练。

## 1. 三个阶段不要混

```text
阶段 1：(obs_t, obs_t+1) -> latent code
使用数据：无动作标签视频

阶段 2：(obs_t, language) -> latent code
使用监督：阶段 1 生成的伪标签

阶段 3：(obs_t, language) -> real action
使用数据：少量真实动作标签
```

预测 latent code 只是阶段 2 的任务，LAPA 最终目标是输出真实动作。

## 2. 对照实验

使用完全相同的少量 action-labeled 数据：

```text
A. direct：随机初始化 -> 真实动作微调
B. latent-pretrained：先做阶段 2 -> 再做真实动作微调
```

必须控制：模型结构、action 数据量、微调 steps、optimizer、seed。

## 3. 作业

打开 `stage2_5/labs/day11_lapa.py`，完成：

```text
make_synthetic_lapa_batch
LAPAToyModel.latent_logits
LAPAToyModel.action_logits
classification_step
copy_pretrained_backbone
```

运行：

```bash
pytest -q stage2_5/tests/test_day11_lapa.py
python -m stage2_5.labs.day11_lapa
```

## 4. 必做实验

- 阶段 2 用至少 1000 个伪标签样本；
- 阶段 3 分别用 16/32/64 个真实动作样本；
- direct 和 pretrained 各跑至少 3 个 seed；
- 报告平均值和标准差，不只报最好一次；
- 保存混淆矩阵和失败样例。

## 5. 资料

- LAPA 论文：https://arxiv.org/abs/2410.11758
- LAPA 官方代码：https://github.com/LatentActionPretraining/LAPA
- LAPA 项目页：https://latentactionpretraining.github.io/
- 本地复习：`stage2/review/Day18_学习笔记.md`

## 6. 验收

- Day 11 测试通过；
- 三阶段的输入、监督和输出分开记录；
- direct/pretrained 对照使用相同 action 数据；
- 不将 toy 准确率外推为真实机器人性能；
- 填写 `stage2_5/review/Day11_实验记录.md`。
