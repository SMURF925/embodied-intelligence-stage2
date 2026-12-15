# Stage 2.5 每日入口索引

> 这是 Stage 2.5 的总导航。所有天数都已提前准备好，不需要等当天再生成。
>
> **Day 5 已通过，当前进入 Day 6。** 下次开始前先用 10 分钟重写 `TinyGPT.generate`。

## 每天固定流程

```text
1. 用 10 分钟重写昨天一个核心函数，API 名称可以查
2. 写出当天关键张量的输入 shape 和目标 shape
3. 运行当天 API 的完整小例子，并只改一个变量
4. 做一两行的模仿练习
5. 进入主实验；按 H1 API -> H2 伪代码 -> H3 完整答案求助
6. 跑测试，填写 shape 解释、修改实验和明日重写项
7. 发给我审阅，再进入下一天
```

求助不是扣分项。完整规则见 [带练学习法与 API 地图](Stage2.5_带练学习法与API地图.md)。

统一运行方式（在仓库根目录）：

```bash
source stage2_5/.venv/bin/activate
python -m pytest stage2_5/tests/test_dayXX_名称.py -q
python -m stage2_5.labs.dayXX_名称
```

## 总入口

| Day | 主题与主讲义 | 动手文件 | 自动检查 | 实验记录 | 设备 | 状态 |
|---:|---|---|---|---|---|---|
| 0 | [双机设备盘点](daily/Day00_双机设备盘点.md) | [环境检查](labs/day00_env_check.py) | 手工核对 | [设备记录](review/Day00_设备记录.md) | Mac + Windows | 已备好 |
| 1 | [课前复习](daily/Day01_课前复习.md) / [Attention](daily/Day01_环境张量与Attention.md) | [day01_attention.py](labs/day01_attention.py) | [5 项测试](tests/test_day01_attention.py) | [实验记录](review/Day01_实验记录.md) | Mac | 已完成 |
| 2 | [课前复习](daily/Day02_课前复习.md) / [Multi-Head Attention](daily/Day02_MultiHeadAttention.md) | [day02_multihead_attention.py](labs/day02_multihead_attention.py) | [7 项测试](tests/test_day02_multihead_attention.py) | [实验记录](review/Day02_实验记录.md) | Mac | 已完成 |
| 2.5 | [PyTorch 张量操作预备课](daily/Day02_5_PyTorch张量操作预备课.md) | [完整例子 + 四个短练习](labs/day02_5_tensor_api.py) | [7 项测试](tests/test_day02_5_tensor_api.py) | [API 练习记录](review/Day02_5_API练习记录.md) | Mac | 已完成，次日重写待回顾 |
| 3 | [课前复习](daily/Day03_课前复习.md) / [RoPE 与 KV Cache](daily/Day03_RoPE与KVCache.md) | [day03_rope_kv_cache.py](labs/day03_rope_kv_cache.py) | [12 项测试](tests/test_day03_rope_kv_cache.py) | [实验记录](review/Day03_实验记录.md) | Mac | 已完成 |
| 4 | [BPE Tokenizer](daily/Day04_BPETokenizer.md) | [day04_bpe.py](labs/day04_bpe.py) | [5 项测试](tests/test_day04_bpe.py) | [实验记录](review/Day04_实验记录.md) | Mac | 已完成 |
| 5 | [Tiny GPT](daily/Day05_TinyGPT.md) | [核心实现](labs/day05_tiny_gpt.py) / [训练实验](labs/day05_training_experiment.py) | [5 项测试](tests/test_day05_tiny_gpt.py) | [实验记录](review/Day05_实验记录.md) | Mac | 已完成 |
| 6 | [训练工程](daily/Day06_训练工程.md) | [day06_training_engineering.py](labs/day06_training_engineering.py) | [5 项测试](tests/test_day06_training_engineering.py) | [实验记录](review/Day06_实验记录.md) | Mac；CUDA 补测 | **当前** |
| 7 | [视频张量与 Patch](daily/Day07_视频张量与Patch.md) | [day07_video_patch.py](labs/day07_video_patch.py) | [4 项测试](tests/test_day07_video_patch.py) | [实验记录](review/Day07_实验记录.md) | Mac | 已备好 |
| 8 | [Toy Video Diffusion](daily/Day08_ToyVideoDiffusion.md) | [day08_video_diffusion.py](labs/day08_video_diffusion.py) | [5 项测试](tests/test_day08_video_diffusion.py) | [实验记录](review/Day08_实验记录.md) | Mac | 已备好 |
| 9 | [真实视频推理](daily/Day09_真实视频推理.md) | [pipeline 审计报告](labs/day09_pipeline_audit.py) | [5 项测试](tests/test_day09_pipeline_audit.py) | [实验记录](review/Day09_实验记录.md) | Mac L0；NVIDIA L1 | 已备好 |
| 10 | [Genie 式 Latent Action](daily/Day10_Genie式LatentAction.md) | [day10_latent_action.py](labs/day10_latent_action.py) | [5 项测试](tests/test_day10_latent_action.py) | [实验记录](review/Day10_实验记录.md) | Mac | 已备好 |
| 11 | [LAPA 三阶段](daily/Day11_LAPA三阶段.md) | [day11_lapa.py](labs/day11_lapa.py) | [5 项测试](tests/test_day11_lapa.py) | [实验记录](review/Day11_实验记录.md) | Mac | 已备好 |
| 12 | [动作表征](daily/Day12_动作表征.md) | [day12_action_representations.py](labs/day12_action_representations.py) | [5 项测试](tests/test_day12_action_representations.py) | [实验记录](review/Day12_实验记录.md) | Mac | 已备好 |
| 13 | [Toy Joint WAM](daily/Day13_ToyJointWAM.md) | [day13_joint_wam.py](labs/day13_joint_wam.py) | [5 项测试](tests/test_day13_joint_wam.py) | [实验记录](review/Day13_实验记录.md) | Mac | 已备好 |
| 14 | [闭环规划与模型利用](daily/Day14_闭环规划与模型利用.md) | [day14_closed_loop_planning.py](labs/day14_closed_loop_planning.py) | [5 项测试](tests/test_day14_closed_loop_planning.py) | [实验记录](review/Day14_实验记录.md) | Mac | 已备好 |
| 15 | [真实策略基线](daily/Day15_真实策略基线.md) | [baseline 报告](labs/day15_baseline_report.py) | [5 项测试](tests/test_day15_baseline_report.py) | [实验记录](review/Day15_实验记录.md) | Mac L0；NVIDIA L1/L2 | 已备好 |

## 单元地图

```text
Day 1-3   Attention -> Multi-Head -> API 预备课 -> RoPE / KV Cache
Day 4-6   Tokenizer -> Tiny GPT -> 训练工程
Day 7-9   视频张量 -> Toy Diffusion -> 真实视频 pipeline
Day 10-11 Latent Action -> LAPA 三阶段
Day 12-14 动作表征 -> Joint WAM -> 闭环规划
Day 15    真实策略 baseline 审计与复现
```

## 外部资源日

Day 9 和 Day 15 可能需要网络、较大模型和 NVIDIA 显卡，因此分级完成：

```text
L0：Mac 上完成代码/配置审计，不声称跑过模型
L1：加载真实 checkpoint，并完成一次有效前向
L2：进入环境做闭环评估，报告多次运行结果
```

Windows 电脑暂时不在身边时，先完成 L0；拿到电脑后补 L1/L2，不阻塞其他 Mac 小实验。

## 阶段级文件

- [带练学习法与 API 地图](Stage2.5_带练学习法与API地图.md)
- [15 天总计划](Stage2.5_学习计划_15天.md)
- [学习进度看板](Stage2.5_学习进度看板.md)
- [双机 GitHub 同步指南](双机GitHub同步指南.md)
- [实验产物说明](artifacts/README.md)
