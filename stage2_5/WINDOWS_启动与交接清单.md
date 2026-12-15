# Windows R9000K 启动与交接清单

> 目标：先确认硬件和 WSL 状态，再决定环境与真实模型路线。不要根据电脑型号猜 GPU，也不要在盘点前同时安装 Windows 和 WSL 两套 Python/CUDA 环境。

## 1. ChatGPT 与项目上下文

使用同一个 ChatGPT 账号时，优先在 Windows 上直接打开当前对话。聊天历史可以跨设备同步，但新对话的 Memory 不保证保留本项目的每个技术细节。

GitHub 负责同步：

- 源码、测试和 Markdown 学习记录；
- 小型 JSON、图片和必要日志；
- 本文件中的学习进度与交接说明。

GitHub 不负责同步 ChatGPT 的聊天内容，也不提交：

- `.venv` 或 Conda 环境；
- 模型 checkpoint；
- 数据集和大型视频；
- API key、密码或登录 token。

如果 Windows 上没有打开当前对话，向新对话发送本文件第 8 节的交接提示，并让它先阅读仓库中的指定文件。

## 2. Mac 交接状态

- [x] 确认 `.gitignore` 排除了环境、checkpoint 和临时文件；
- [x] 提交 Stage 2 后半段、Stage 2.5 和本交接清单；
- [x] 推送到 `origin/main`；
- [x] Windows 已成功读取私有仓库，并将设备审计推回 GitHub；
- [x] 提交前核对文件清单，未纳入凭据或大型权重。

当前远程仓库：

```text
https://github.com/SMURF925/embodied-intelligence-stage1.git
```

## 3. Windows 第一次只做设备盘点

打开 **PowerShell**，逐条执行。第一轮不要安装 CUDA Toolkit、Conda、PyTorch 或模型。

### 3.1 GPU 与驱动

```powershell
nvidia-smi
```

如果命令不存在：

```powershell
Get-CimInstance Win32_VideoController |
  Select-Object Name, DriverVersion, AdapterRAM
```

需要记录：GPU 名称、显存总量、Driver Version。

### 3.2 Windows、CPU 与内存

```powershell
Get-ComputerInfo |
  Select-Object WindowsProductName, WindowsVersion, OsBuildNumber
```

```powershell
Get-CimInstance Win32_ComputerSystem |
  Select-Object Manufacturer, Model, TotalPhysicalMemory
```

```powershell
Get-CimInstance Win32_Processor |
  Select-Object Name
```

### 3.3 磁盘空间

```powershell
Get-Volume |
  Where-Object DriveLetter |
  Select-Object DriveLetter, FileSystemLabel, SizeRemaining, Size
```

模型和数据建议放在空间较大的 SSD，不要默认全部放系统盘。

### 3.4 WSL 状态

```powershell
wsl --status
```

```powershell
wsl -l -v
```

重点确认是否已有 Ubuntu，以及 `VERSION` 是否为 `2`。

## 4. 把结果发回当前对话

发送以下原始输出，不要只写“应该是 RTX 3070”：

```text
1. nvidia-smi
2. Windows/CPU/内存
3. 磁盘剩余空间
4. wsl --status
5. wsl -l -v
```

同时填写：

```text
stage2_5/review/Day00_设备记录.md
```

设备信息确认后，再决定：

- 使用 WSL2 还是 Windows 原生 Python；
- Python 与 PyTorch 版本；
- 是否需要安装完整 CUDA Toolkit；
- Day 9 和 Day 15 能否在本机运行。

## 5. 推荐开发方式

研究仓库通常优先支持 Linux，因此预期方案是：

```text
Windows 主机：NVIDIA 驱动、文件管理、浏览器
WSL2 Ubuntu：Git、Python、PyTorch、实验命令
VS Code + WSL 扩展：编辑 WSL 中的项目
```

只有盘点确认 WSL2 可用后才执行安装或修复。WSL2 中不要安装 Linux NVIDIA 显示驱动；GPU 驱动由 Windows 主机提供。

项目只克隆一份。若采用 WSL2，推荐放在 Linux home 下，例如：

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/SMURF925/embodied-intelligence-stage1.git
cd embodied-intelligence-stage1
code .
```

不要同时在 `C:\` 和 WSL home 各维护一份会被编辑的仓库。

## 6. 双机 Git 同步规则

开始学习前：

```bash
git status
git pull --rebase origin main
```

完成一次实验后：

```bash
git status
git add <本次修改的文件>
git commit -m "完成 Windows GPU 实验"
git push origin main
```

规则：

1. 换电脑前必须 commit 并 push；
2. 到另一台电脑后先 pull 再修改；
3. 同一时间不要在两台电脑修改同一个 Day；
4. 不使用网盘同步整个 Git 仓库；
5. checkpoint 和数据只记录来源、版本、路径与校验值，不进普通 Git。

## 7. Windows 后续实验顺序

设备信息和 CUDA 张量计算已记录在 `review/Day00_设备记录.md`。接下来的操作和记录要求见 [`daily/Windows_下一步实操.md`](daily/Windows_下一步实操.md)。

- [x] W0：验证 WSL2 能看到 NVIDIA GPU；
- [x] W1：创建独立 Python 环境并验证 `torch.cuda.is_available()`；
- [ ] W2：运行 Stage 2.5 全部 CPU/CUDA 测试；
- [ ] W3：补做 Day 6 的 CUDA FP32/FP16/BF16、速度和显存对照；
- [ ] W4：先筛选适合 6 GiB 显存与剩余磁盘的视频 checkpoint，再尝试 Day 9 L1 推理；
- [ ] W5：保存版本、命令、seed、显存、耗时和输出视频；
- [ ] W6：根据实测资源选择可运行的轻量 baseline；Cosmos Policy 先保留 L0 审计；
- [ ] W7：对选定且可运行的真实策略完成 L1 有效输出检查；
- [ ] W8：资源允许时再做固定协议的 L2 小规模评测。

任何大型下载前先确认模型大小、磁盘位置和停止条件。

## 8. 新对话交接提示

在 Windows 上无法继续当前对话时，把下面内容发给新的 ChatGPT/Codex 对话：

```text
我正在学习具身智能，项目仓库是：
https://github.com/SMURF925/embodied-intelligence-stage1

当前进度：Stage 2 概念课程已完成；Stage 2.5 Day 1-14 的 toy 代码和实验已完成；Day 15 暂停。现在准备使用 Lenovo R9000K 2021 Windows 游戏本补做 CUDA、真实视频推理和 VLA/WAM baseline。

请先阅读这些文件，不要直接安装软件：
1. stage2_5/WINDOWS_启动与交接清单.md
2. stage2_5/daily/Day00_双机设备盘点.md
3. stage2_5/review/Day00_设备记录.md
4. stage2_5/review/第二阶段总复习与掌握度检查.md
5. stage2_5/Stage2.5_学习计划_15天.md

我的数学和 PyTorch 基础一般。遇到新 API 时，先解释参数、输入/输出 shape，并给不超过 8 行的最小例子，不要直接给完整 TODO 答案。

现在先带我完成 Windows 设备盘点。我会发送 nvidia-smi、系统内存、磁盘和 WSL 输出。在看见这些输出前，不要猜 GPU 型号，也不要让我安装 CUDA Toolkit 或大型模型。
```

