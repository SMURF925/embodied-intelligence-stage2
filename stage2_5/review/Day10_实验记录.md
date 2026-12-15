# Stage 2.5 Day 10 实验记录

> 2026-12-02 Windows 交接复核：仓库现有 `stage2_5/artifacts/day10/metrics.json` 包含 400 条转移的统计，四个 code 的纯度均为 100%，`interventions.png` 和各 code 图像存在。修复了 JSON 中原先指向 Mac 的绝对路径，改为从项目根目录起算的相对路径；本机未重新运行依赖 PyTorch 的实验。WSL 中用下方命令复核后再记录新的测试结果。

```bash
cd '/mnt/d/具身智能/embodied-intelligence-stage1'
~/.venvs/embodied-stage25/bin/python -m pytest -q stage2_5/tests/test_day10_latent_action.py
~/.venvs/embodied-stage25/bin/python -m stage2_5.labs.day10_experiments
```

## 带练记录（先填）

- 今天新用的 API：`torch.arange`、`Tensor.item`、广播减法、`Tensor.square/sum/argmin`、`torch.Generator`、`torch.randint`、`torch.stack`、`Tensor.min/argmax`、`torch.bincount`、`Tensor.round/to`
- 最高求助等级：`H3`（查看了 K-means 完整实现和最远点初始化）
- 我做的单变量修改：只把 K-means 的随机中心初始化改成最远点初始化，保持后续分配/更新循环不变。
- 修改前的预测：随机初始化可能重复选中同一方向，因而漏掉一个方向；最远点初始化应能覆盖四个分离区域。
- 实际结果：随机初始化时四个理想方向只得到 3 个不同 code；改用最远点初始化后得到 4 个 code，全部测试通过。
- 明天要脱离完整答案重写的函数：`kmeans`（至少重写分配/更新循环），并口述 `center_of_mass` 的加权平均公式。


> 完成日期：2026-11-26

```text
dataset size / seed：400（每个方向 100） / 107
transition feature：[delta_row, delta_col]，shape = [400, 2]
centroids：[[-1,0], [1,0], [0,-1], [0,1]]
pytest：5 passed
```

## Code 对应表

| code | top direction | purity | intervention output |
|---:|---|---:|---|
| 0 | up | 100% | [7,8] |
| 1 | down | 100% | [9,8] |
| 2 | left | 100% | [8,7] |
| 3 | right | 100% | [8,9] |

## 结论

可重建证据：code centroid 能恢复对应的二维位移，并由新位置重新渲染出下一帧。

可分类证据：混淆矩阵是对角线的 100/100/100/100，四个 code 的 purity 均为 100%。

可干预证据：对同一起点 [8,8] 分别注入 code 0/1/2/3，下一位置分别变为 [7,8]/[9,8]/[8,7]/[8,9]。

为什么还不能声称真实可执行：code 只控制玩具像素方块，没有映射到真实机器人的电机命令，也没有经过真实动力学和闭环验证。

失败样例：seed=1 的简单随机初始化索引为 [5,2,44,69]，前两个中心来自同一方向，导致一个方向缺失，最终只分出 3 个有效方向。code ID 本身也可任意置换，必须用 centroid 或混淆矩阵事后解释。
