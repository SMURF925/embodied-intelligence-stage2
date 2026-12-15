# 实验产物目录

这里保存 Stage 2.5 生成的图像、视频、日志和小型指标文件。

大模型 checkpoint 不要提交到 Git。`.pt`、`.pth`、`.ckpt` 和 `.safetensors` 已被忽略；需要共享时记录官方下载地址、文件名、版本和校验值。

推荐按天保存：

```text
artifacts/
├── day05/   loss 曲线、采样文本、小 checkpoint
├── day07/   原视频、重建视频、shape 记录
├── day08/   去噪过程与条件对照
├── day09/   pipeline 报告、生成视频、运行日志
├── day10/   codebook、混淆矩阵、干预结果
├── day13/   WAM 消融表
├── day14/   闭环轨迹
└── day15/   baseline_report.json、日志、成功/失败轨迹
```

文本日志和小型 JSON 可以提交；大视频、模型权重以及含隐私的数据先检查大小和内容，再决定是否上传。
