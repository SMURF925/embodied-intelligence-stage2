# Stage 2.5 Day 1：环境、张量与 Attention 实作

> 今日只完成两个核心模块：Causal Mask 与 Scaled Dot-Product Attention。不要直接复制成熟实现，先根据 shape 和公式写自己的版本。

开始前先完成 `Day01_课前复习.md` 和其中的 warm-up。忘记 Stage 2 内容是正常的，这一步就是把“读过”重新变成可操作记忆。

## 1. 今日验收

完成后必须有：

- 独立 Python 3.12 环境；
- PyTorch 能识别 R9000K 的 CUDA；Mac 备用路线则识别 Apple MPS；
- `make_causal_mask` 不再抛出 `NotImplementedError`；
- `scaled_dot_product_attention` 不再抛出 `NotImplementedError`；
- Day 1 测试全部通过；
- 一份实验记录。

## 2. 先完成 Day 0

先执行 `Day00_双机设备盘点.md`。如果 Windows 的 NVIDIA GPU 可用，Day 1 优先在 R9000K 上完成；Mac 路线保留为备用。

## 3. 为什么固定 Python 3.12

你当前默认 `python3` 是 3.14.5，且没有 PyTorch、NumPy 和 Matplotlib。虽然 PyTorch 官方目前支持较新的 Python，但独立使用 3.12 能减少后续旧机器人仓库与科学计算依赖的兼容问题，也不会污染 Conda base。

## 4. 建立环境

### 路线 A：Windows 原生 Conda

适合先快速完成 Day 1-8。打开 Anaconda Prompt：

```powershell
conda create -n embodied-stage25 python=3.12 -y
conda activate embodied-stage25
python -m pip install --upgrade pip
```

然后根据 PyTorch 官方安装选择器选择 `Windows + Pip + CUDA`，执行它给出的当前命令。PyTorch 安装完成后再安装其余依赖：

```powershell
python -m pip install numpy scipy matplotlib pytest einops tqdm pillow imageio imageio-ffmpeg
```

### 路线 B：WSL2 Ubuntu

更适合一路延续到 Day 9 和 Day 15 的 Linux-first 仓库。安装命令要等 Day 0 确认 WSL2 状态后锁定，不要在 WSL 中安装第二份 NVIDIA 显示驱动。

### 路线 C：Mac 备用

Mac 环境已经创建在项目内的 `stage2_5/.venv`，依赖也已安装。当前 macOS 14.3 与 PyTorch 2.15 的 MPS 矩阵乘法实测发生底层崩溃，因此 Day 1-4 默认使用 CPU，CUDA 实验留给 R9000K。

在仓库根目录激活：

```bash
source stage2_5/.venv/bin/activate
```

确认当前解释器来自新环境：

```bash
which python
python --version
```

预期：路径包含 `embodied-stage25`，版本为 Python 3.12.x。

## 5. 环境检查

运行：

```bash
python stage2_5/labs/day00_env_check.py
```

Windows CUDA 正常时 `device` 应为 `cuda`；当前 Mac 安全默认值为 `cpu`：

```text
torch: ...
device: cuda 或 cpu
matrix result shape: (128, 128)
finite: True
```

若 CUDA/MPS 暂时不可用，先用 CPU 完成 Attention 正确性实验，不要让设备配置盖过今天的学习目标。把完整输出保留下来，后续再排查。

## 6. 公式和 Shape

输入：

\[
Q\in\mathbb R^{B\times H\times N_q\times d_k}
\]

\[
K\in\mathbb R^{B\times H\times N_k\times d_k}
\]

\[
V\in\mathbb R^{B\times H\times N_k\times d_v}
\]

第一步，交换 `K` 最后两个维度：

\[
K^T\in\mathbb R^{B\times H\times d_k\times N_k}
\]

第二步，计算注意力分数：

\[
S=\frac{QK^T}{\sqrt{d_k}}
\in\mathbb R^{B\times H\times N_q\times N_k}
\]

第三步，mask 后沿最后一维 softmax：

\[
P=\operatorname{softmax}(S) 
\]

每一行表示一个 Query 对所有 Key 的权重，所以每行和应接近 1。

第四步，加权 Value：

\[
O=PV
\in\mathbb R^{B\times H\times N_q\times d_v}
\]

## 7. Causal Mask

长度为 4 时，允许位置应为：

```text
T F F F
T T F F
T T T F
T T T T
```

第 `i` 个 Query 只能看 `j <= i` 的 Key。

本实验约定 mask 中：

- `True`：允许关注；
- `False`：禁止关注。

禁止位置在 softmax 前填成负无穷，使其 softmax 权重变为 0。

## 8. 亲手完成 TODO

打开：

`stage2_5/labs/day01_attention.py`

只完成这两个函数：

```text
make_causal_mask
scaled_dot_product_attention
```

限制：

- 不调用 `torch.nn.functional.scaled_dot_product_attention`；
- 不直接照搬网上完整答案；
- 必须返回 `output` 和 `weights`，方便观察；
- 必须支持可选 mask。

## 9. 逐步测试

先只跑 mask：

```bash
pytest -q stage2_5/tests/test_day01_attention.py -k causal
```

再跑 attention：

```bash
pytest -q stage2_5/tests/test_day01_attention.py
```

最后看真实权重：

```bash
python stage2_5/labs/day01_attention.py
```

不要只发“测试通过”。把输出中的 mask、weights shape、row sums 和第一行 attention weights 保存到实验记录。

## 10. 必做实验

### 实验 A：去掉缩放

暂时把 `/ sqrt(d_k)` 去掉，将输入整体乘以 10，观察 softmax 最大权重怎样变化。然后恢复正确实现。

问题：为什么大维度点积或大数值输入会让 softmax 过尖？

### 实验 B：去掉 Causal Mask

对同一组 Q/K/V，比较 mask 和 no-mask 的第一个 Query 权重。

问题：为什么训练语言模型时，不加 mask 会造成“偷看答案”？

### 实验 C：改变 Value

保持 Q/K 不变，只修改 V。观察 weights 和 output 哪一个变化。

问题：这如何说明 Q/K 决定“看谁”，V 决定“取什么内容”？

## 11. 填实验记录

文件：

`stage2_5/review/Day01_实验记录.md`

至少填写：

- 环境检查输出；
- pytest 输出；
- 三个实验的观察；
- 一个尚未解决的问题。

## 12. 提交给我验收

完成后直接说“Stage 2.5 Day 1 完成”，并保留代码和实验记录。我会检查：

1. 是否真的运行；
2. mask 语义是否一致；
3. softmax 维度是否正确；
4. 是否处理缩放；
5. 结论是否由实验支持。

Day 1 通过后再生成 Day 2 的 Multi-Head Attention 作业。
