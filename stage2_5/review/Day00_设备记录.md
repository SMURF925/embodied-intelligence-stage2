# Stage 2.5 Day 0 设备记录

> 检查日期：2026-12-02。Windows/Git 数据由本机只读检查得到；WSL 内部数据来自用户提供的安装验收输出。Codex 当前受限进程调用 WSL 返回 `E_ACCESSDENIED`，无法代替用户终端复测。

## Windows R9000K

```text
Windows 版本：Windows 10 家庭中文版 22H2，Build 19045.6466
CPU：AMD Ryzen 7 5800H with Radeon Graphics（Windows 注册表读取）
系统内存：16 GiB
GPU：NVIDIA GeForce RTX 3060 Laptop GPU
显存：6144 MiB（6 GiB）
NVIDIA Driver：617.42
系统盘剩余空间：C 盘约 6.46 GiB（2026-12-02 本机检查）
计划存放模型的磁盘及剩余空间：D 盘约 54.47 GiB（2026-12-02 本机检查）；大型模型尚未选择
```

### `nvidia-smi`

```text
Windows 查询命令：nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 617.42

用户提供的 WSL 验收：nvidia-smi -L 识别到 RTX 3060 Laptop GPU；
/dev/dxg 和 /usr/lib/wsl/lib/libcuda.so 存在。
PyTorch 2.12.1+cu126：torch.cuda.is_available() = True；
torch.ones(2, device='cuda') = tensor([1., 1.], device='cuda:0')。
```

### WSL

```text
wsl --status：默认版本 2
wsl -l -v：Ubuntu，VERSION 2
发行版：Ubuntu 24.04 LTS；内核 6.18.40.1-microsoft-standard-WSL2
位置：D:\WSL\Ubuntu\ext4.vhdx
默认用户：ubuntu（uid 1000）；systemd 已启用
WSL 内存/交换空间：用户验收时 6.7 GiB / 2 GiB
```

## Mac

```text
架构：Apple Silicon arm64
系统：macOS 14.3
默认 Python：3.14.5
当前 PyTorch：未安装
```

## 最终设备分工

```text
主要开发环境：WSL2 Ubuntu；Python 3.12.3；虚拟环境 /home/ubuntu/.venvs/embodied-stage25
CUDA 实验：WSL2 内执行；PyTorch 2.12.1+cu126、torchvision 0.27.1+cu126 已装，CUDA 张量计算已通过
文档与 Git：工作树位于 D:\具身智能\embodied-intelligence-stage1，WSL 路径为 /mnt/d/具身智能/embodied-intelligence-stage1；交接开始时 main 提交为 e00fe6c5c6d4de7d6287ea6786fd6b795daa6ec5
GitHub：WSL 中 git ls-remote origin HEAD 返回同一提交；私有仓库读取已验证，首次真实推送再验证写入权限
大型 checkpoint：先核对显存、磁盘、官方要求与资源上限；Cosmos L1/L2 预案是云端
模型文件存放位置：待定；不放 C 盘，权重和数据不提交 Git
```
