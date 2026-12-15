# Stage 2.5 学习进度看板

> `已阅读` 不算完成。只有代码、运行证据和实验记录三者齐全，才能标记 `已完成`。

## 总进度

| 单元 | Day | 状态 | 核心产物 |
|---|---:|---|---|
| Transformer 与训练工程 | 1-6 | 已完成 | tiny GPT + CPU/CUDA 训练工程对照 |
| 视频生成 | 7-9 | 已完成（Day 8 条件效应未证实） | toy video diffusion + CogVideoX L1 真实推理 |
| Latent Action | 10-11 | 已完成 | 可干预 latent code 系统 |
| Action / WAM 实验 | 12-14 | 已完成 | 表征对照 + WAM 消融 |
| 真实 Baseline | 15 | 已完成（小规模 L2） | checkpoint L1 + 两任务各 10 回合闭环记录 |

## 每日记录

| Day | 实验 | 状态 | 运行证据 | 一句实验结论 |
|---:|---|---|---|---|
| 0 | 双机设备盘点 | 已完成 | Windows `nvidia-smi`；WSL2 `wsl -l -v`、`nvidia-smi -L`；CUDA 张量计算；`review/Day00_设备记录.md` | RTX 3060 Laptop GPU 6 GiB 在 WSL2 可见；PyTorch CUDA 张量计算已通过 |
| 1 | 环境、张量与 Attention | 已完成 | `5 passed` | 缩放控制 softmax 尖锐程度，mask 阻止读取未来，V 改变输出不改变权重 |
| 2 | Multi-Head Attention | 已完成 | `7 passed` | 多头拆分投影后的特征维，每个 head 对同一批 token 独立计算 |
| 2.5 | PyTorch 张量操作预备课 | 已完成，次日重写待回顾 | `7 passed` | `...` 保留前置维；stack 新增轴；cat 沿指定轴接长；广播完成绝对位置比较 |
| 3 | RoPE 与 KV Cache | 已完成 | `12 passed` | RoPE 通过 Q/K 影响位置相关的匹配分数，KV Cache 与整段计算在浮点精度内一致 |
| 4 | BPE Tokenizer | 已完成 | `5 passed` | train 学习确定性 merge，encode 按顺序应用，decode 先拼 bytes 再统一 UTF-8 解码 |
| 5 | Tiny GPT | 已完成 | `5 passed`; checkpoint reload error `0` | 72,768 参数模型学会重复小语料，但三组采样一致暴露了明显过拟合 |
| 6 | 混合精度、裁剪、DDP、Scaling | 已完成 | 5 passed；CPU 裁剪/累积/混合精度/Scaling；WSL2 CUDA 对照 | 累积更新与整批接近；小模型 CPU BF16 不保证更快 |
| 7 | 3D 压缩与 Spacetime Patch | 已完成 | 4 passed；`artifacts/day07/metrics.json` 和 GIF | patch 增大使 token 数下降；toy 重建 MSE 接近零不代表真实视频质量 |
| 8 | Toy Video Diffusion | 已完成（条件效应未证实） | 5 passed；`artifacts/day08/metrics.json` 和 GIF | 去噪 loss 下降，但条件打乱 MSE 几乎不变，不能证明方向条件被利用 |
| 9 | 真实视频生成推理 | 已完成 L1 | A10 CogVideoX 可播放非全白 MP4、JSON、预览图 | 真实视频推理链路跑通，质量与泛化仍有限 |
| 10 | Genie 式 Latent Action | 已完成 | 5 passed；`artifacts/day10/metrics.json` 和干预图 | code 与方向可对应，但不是机器人可执行动作 |
| 11 | LAPA 三阶段 | 已完成 | 5 passed；`artifacts/day11/metrics.json` | 预训 latent 不自动对齐真实动作，需动作监督 |
| 12 | Binning / DCT / Flow | 已完成 | 5 passed；`review/Day12_实验记录.md` | 分桶有量化误差；DCT 压缩平滑轨迹；Flow 预测速度 |
| 13 | Toy Joint WAM 与消融 | 已完成 | 5 passed；`artifacts/day13/metrics.json` | 打乱动作损害动作预测；Future Loss 需验证对控制的实际贡献 |
| 14 | Planner 与 Model Exploitation | 已完成 | 5 passed；`artifacts/day14/metrics.json` | 最大化错误模型得分可放大乐观误差 |
| 15 | Cosmos Policy + LIBERO | 已完成（小规模 L2） | A10 前向 `(16, 7)`；任务 0、1 各 10/10，日志逐条核验 | 可运行的真实策略在两个相近任务的前 10 个初始状态均成功；不能外推整个基准 |

## 每日验收格式

```text
完成的 TODO：
测试：通过 __ / __
主要输出文件：
遇到的错误：
只改了哪个变量：
我能从结果支持什么结论：
我不能从结果支持什么结论：
今天新用的 API：
最高求助等级：H0 / H1 / H2 / H3
我做的单变量修改：
明天要脱离完整答案重写的函数：
```

`已备好` 表示讲义、lab、测试和记录模板已存在；只有填入运行证据和实验结论后才能改为 `已完成`。

2026-12-15 整体复测：`stage2_5/tests` 103 passed。Day 6–8 的个人求助等级与次日重写情况未记录，本次仅根据保留的实验输出补客观证据。Assignment 1 的本地离线子集 28 passed、2 skipped；另 12 项 `tiktoken` 对照因运行环境无法下载其编码文件而未验证，不计入这 103 项。

求助等级不影响完成评价。使用 H3 后，只要能解释 shape、做修改实验并在次日完成重写，仍然是有效学习。
