# Stage 2.5 Day 0：双机设备盘点

> 这一步不安装软件，约 15 分钟。目标是确认 R9000K 的准确 GPU、显存和 WSL2 状态，再决定 Stage 2.5 的主力机器。

## 1. 暂定设备分工

```text
Windows R9000K：CUDA 训练、视频推理、WAM checkpoint
Mac：课程文档、Git、代码阅读、轻量 CPU/MPS 验证
GitHub 仓库：两台机器之间同步代码和实验记录
```

最终分工要等设备盘点后确认。

## 2. Windows PowerShell 检查

在 R9000K 上打开 PowerShell，逐条执行：

```powershell
nvidia-smi
```

```powershell
Get-CimInstance Win32_ComputerSystem |
  Select-Object Manufacturer, Model, TotalPhysicalMemory
```

```powershell
Get-Volume |
  Where-Object DriveLetter |
  Select-Object DriveLetter, FileSystemLabel, SizeRemaining, Size
```

```powershell
wsl --status
wsl -l -v
```

如果 `nvidia-smi` 不存在，再执行：

```powershell
Get-CimInstance Win32_VideoController |
  Select-Object Name, DriverVersion, AdapterRAM
```

不要根据“R9000K 2021”直接猜 GPU。这个型号可能有不同显卡配置，Stage 2.5 最关心的是 `nvidia-smi` 中的 GPU Name 和 Memory-Total。

## 3. 结果怎样影响路线

| NVIDIA 显存 | 本地必做 | 视频/WAM 安排 |
|---:|---|---|
| 6 GB | Transformer、tiny GPT、toy video、latent action、toy WAM | 真实视频模型要小模型/卸载；Cosmos 转云端 |
| 8 GB | 上述全部，可尝试更多本地推理 | Cosmos 官方最低值接近上限，是否可跑要实测 |
| 12-16 GB | Stage 2.5 大部分实验 | 优先尝试 CogVideo 量化/卸载与 Cosmos L1 |
| 16 GB 以上 | 更宽松的本地推理 | 仍不建议从头训练大型 WAM |

显存不是唯一限制。还要确认：

- 系统内存，建议至少 16 GB，视频模型更偏好 32 GB；
- SSD 剩余空间，建议至少预留 80-150 GB；
- Windows NVIDIA 驱动版本；
- 是否已启用 WSL2。

## 4. 为什么优先考虑 WSL2

Cosmos Policy、LIBERO、iVideoGPT 等研究仓库通常以 Linux/CUDA 为主要环境。WSL2 可以在 Windows 中运行 Ubuntu 工具链并使用 NVIDIA GPU，减少后面换环境的次数。

重要边界：

- 必须是 WSL2，WSL1 不支持 GPU 加速；
- Windows 主机安装 NVIDIA 驱动；
- 不要在 WSL 中再安装 Linux 显示驱动；
- PyTorch 自带所需 CUDA runtime 时，基础学习通常不需要先装完整 CUDA Toolkit；
- 只有编译自定义 CUDA 扩展时，才进一步安装匹配版本的 Toolkit。

官方参考：

- NVIDIA CUDA on WSL：https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- Microsoft WSL 安装：https://learn.microsoft.com/windows/wsl/install
- PyTorch 安装选择器：https://pytorch.org/get-started/locally/

## 5. 把结果填入记录

文件：`stage2_5/review/Day00_设备记录.md`

把 PowerShell 原始输出保留，不要只写“显卡应该是 3070”。

## 6. 发给我验收

把以下三项发给我：

```text
1. nvidia-smi 完整输出
2. wsl -l -v 输出
3. 内存和磁盘剩余空间
```

我会据此把 Day 1 的安装命令锁定为 Windows 原生 CUDA 或 WSL2 CUDA，并判断 Day 9、Day 15 能否在本机完成。
