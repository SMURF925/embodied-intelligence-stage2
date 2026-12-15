# 具身智能第二阶段：从视频生成到 World Action Model

本仓库按第二阶段的任务整理学习、代码和小规模复现成果，供指导者审阅。主线是 Transformer/训练工程 → 视频生成 → latent action → WAM 路线选择 → Cosmos Policy + LIBERO 验证。

**建议从 [导师审阅入口](导师审阅入口.md) 开始。** 它按原任务 `2-1` 至 `第 6 步` 逐项链接笔记、代码、测试和实验，并写明证据边界。

## 目录

- [原任务的公开版清单](stage2/source/第二阶段_任务清单.md)
- [Stage 2：30 天计划](stage2/Stage2_学习计划_30天.md)、[学习笔记](stage2/review/README.md)、[进度看板](stage2/Stage2_学习进度看板.md)
- [Stage 2.5：15 天实践](stage2_5/README.md)、[实验记录](stage2_5/review/)、[测试](stage2_5/tests/)
- [逐项成果核对与未完成事项](stage2/review/第二阶段成果核对_2026-12-15.md)

## 证据边界

Stage 2.5 的 103 个本地测试通过。CogVideoX 有 A10 上生成的 49 帧 MP4，但画质有限。Cosmos Policy 在 `libero_10` 的任务 0、1 各 10 个默认初始状态中均成功；这不是完整 LIBERO-10 或论文成功率复现。Day 8 的条件扩散实验虽已运行，正确与打乱条件的误差几乎相同，尚不能证明模型学会条件控制。

本仓库不含云端模型权重、安装包或个人参考资料。`stage2_5/assignment1_basics/` 保留 Stanford CS336 官方作业材料及原始 MIT 许可；此处的学习笔记与实验记录不因此自动适用该许可。公开版不含原指导 PDF，只保留按编号整理的任务清单。

## 本地检查

```bash
python -m pytest stage2_5/tests -q
```

请先安装相应依赖；完整复现实验需要额外的模型权重、数据、设备和评测环境。
