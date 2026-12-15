# Stage 2.5 Day 10：Genie 式 Latent Action 小实验

> 目标不是复现 11B 模型，而是用可视化数据证明“从帧变化提取离散 latent code，并用 code 干预未来”。

> 代码前置：运行 `python -m stage2_5.labs.api_warmups 10`，先看坐标网格、距离、`argmin` 与 `bincount` 的完整小例子。

## 1. 数据流

```text
frame_t + frame_t+1
-> transition feature
-> k-means / vector quantization
-> discrete latent code
-> 用 code 的 centroid 控制下一帧
```

本实验有真实方向标签，但聚类时不允许使用它。标签只用于事后解释 code。

## 2. 四个不同的证据层级

```text
可重建：code 能帮助预测下一帧
可分类：code 与方向有稳定对应
可干预：手动换 code 会改变生成方向
可执行：code 能映射到真实机器人动作
```

Day 10 只目标到“可干预”，不声称真实机器人可执行。

## 3. 作业

打开 `stage2_5/labs/day10_latent_action.py`，完成：

```text
render_square
center_of_mass
transition_feature
kmeans
assign_codes
confusion_matrix
intervene
```

运行：

```bash
pytest -q stage2_5/tests/test_day10_latent_action.py
python -m stage2_5.labs.day10_latent_action
```

## 4. 必做实验

- 生成上下左右各至少 100 个 transition；
- 不看方向标签学习 4 个 code；
- 使用 confusion matrix 找每个 code 最常对应的方向；
- 把同一初始帧分别注入 4 个 code，保存 4 个下一帧；
- 记录空间对称导致的 code ID 任意置换问题。

## 5. 资料

- Genie 论文：https://arxiv.org/abs/2402.15391
- 本地复习：`stage2/review/Day16_学习笔记.md`、`Day17_学习笔记.md`

## 6. 验收

- Day 10 测试通过；
- code-direction confusion matrix 可解释；
- 干预 code 能稳定改变方向；
- 明确区分可干预与真实动作可执行；
- 填写 `stage2_5/review/Day10_实验记录.md`。
