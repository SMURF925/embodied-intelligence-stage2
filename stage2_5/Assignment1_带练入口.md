# CS336 Assignment 1 带练入口

## 目标与版本

目标：完成官方 2025 Assignment 1 的核心实现和测试，在单卡上训练一个 TinyStories 小 GPT，保存 checkpoint，输出至少一段可读采样，并在自己的笔记中标出 causal mask 与 KV cache 的实现位置。

当前 Attention、causal mask 与独立 KV cache 实现的代码摘录和行号见 [`review/Assignment1_Attention_CausalMask_KVCache_代码笔记.md`](review/Assignment1_Attention_CausalMask_KVCache_代码笔记.md)。当前训练是在 CPU 上完成，且 KV cache 尚未接入小 GPT 的生成路径；不要把这两项记作已完成。

学生脚手架在 [`assignment1_basics/`](assignment1_basics/)，来源是 [Stanford CS336 官方仓库](https://github.com/stanford-cs336/assignment1-basics/tree/spring2025)，固定版本 `430e2c844e29f8aad8f9330e8706db9cb508241f`。完整题目见 [`assignment1_basics/cs336_spring2025_assignment1_basics.pdf`](assignment1_basics/cs336_spring2025_assignment1_basics.pdf)，测试入口是 `assignment1_basics/tests/adapters.py`。原版 LICENSE 和测试数据一并保留。

这份作业比已有 TinyGPT 更严格：核心层、cross-entropy 和 AdamW 要按题目要求自己实现，不能直接用 `nn.Linear`、`nn.Embedding`、`F.cross_entropy` 或 `torch.optim.AdamW` 代替。已有 `stage2_5/labs` 可用于回想概念，但不作为官方测试的实现直接粘贴。KV cache 是额外验收，官方 A1 没有要求；等模型跑通后再做。

## 学习节奏

每次约 2 小时，只推进一个小接口：

1. 读该接口的参数、输出和形状；遇到新 API 先跑不超过 8 行的独立例子。
2. 自己写 2-5 行伪代码，再实现；允许查 PyTorch 文档，不看现成解答。
3. 接到 `tests/adapters.py`，只运行相关测试；修错时先预测结果。
4. 记录一次输入/输出和卡点；隔天不看完整实现重写关键函数。

我负责解释、给分级提示、读你的代码与测试输出；你负责写作业核心实现。课程页面也说明本作业需要学生自己完成实现，AI 可用于低层编程和概念问题。[课程说明](https://cs336.stanford.edu/spring2025/#coursework)

## 路线与验收

| 阶段 | 核心内容 | 验收证据 | 状态 |
|---|---|---|---|
| 0 | 看懂官方目录、PDF、adapter，建立独立环境 | 能说明 adapter 连接了什么；首个测试能运行 | 当前 |
| 1 | byte-level BPE、特殊 token、encode/decode | 官方 BPE/tokenizer 测试通过；小文本无损往返 | 待做 |
| 2 | Linear、Embedding、RMSNorm、SwiGLU、RoPE、softmax、attention | 官方 model 测试逐组通过；写出关键 shape | 待做 |
| 3 | Transformer block、完整 LM、cross-entropy | 随机输入前向及 loss 测试通过 | 待做 |
| 4 | AdamW、学习率调度、裁剪、取 batch、checkpoint | optimizer/data/serialization 测试通过 | 待做 |
| 5 | TinyStories tokenizer、训练/验证、采样 | 保留训练曲线、验证 loss、checkpoint、采样文本 | 待做 |
| 6 | 代码标注与 KV cache 扩展 | 笔记给出具体文件和行号；整段/逐 token 输出接近 | 待做 |

官方手册还含 OWT leaderboard 和多组消融。它们是后续拓展；当前先完成能独立训练和采样的核心闭环。

## 双机分工

- Mac：读题、写代码、跑小测试、用短文本调 tokenizer；不下载完整训练数据。
- Windows WSL2：同一 Git 仓库拉取代码，先跑测试，再用 RTX 3060 6 GiB 训练低资源 TinyStories 配置。模型大小和 batch 先做显存实测；OOM 时缩小配置。
- 大语料、模型权重和 checkpoint 不提交 Git；提交源码、测试记录与短采样。跨电脑前先 push，到另一台电脑后先 pull。

官方手册提供 40M tokens 的低资源训练建议；这是参考量，不是这台 RTX 3060 的速度或显存保证。先从更小的调试跑起，再决定正式训练配置。

## 第一课：认识 adapter

打开 `assignment1_basics/tests/adapters.py`，找到 `run_train_bpe` 和 `get_tokenizer`，先别写实现。只回答：

1. `run_train_bpe` 的三个输入参数分别是什么意思？返回的 `vocab` 与 `merges` 分别是什么类型？
2. `tests/test_train_bpe.py` 为什么不直接调用你的函数，而是通过 adapter？
3. 现有 `stage2_5/labs/day04_bpe.py` 与官方要求的差别至少找出两个。提示：看预分词、特殊 token、`vocab_size` 的语义。

Mac 已用现有 `stage2_5/.venv` 加装 `jaxtyping` 与 `regex`，跑过 `tests/test_train_bpe.py::test_train_bpe`：它在 `tests/adapters.py` 的 `NotImplementedError` 处失败，属于尚未实现时的预期基线，不是安装故障。不要一次运行全套测试后被大量预期中的失败淹没。

第一段代码任务：完成 `assignment1_basics/cs336_basics/bpe.py` 中的 `split_special_tokens`。先让一个特殊 token、多个特殊 token、空列表三个小例子都得到预期结果；再进入官方 `run_train_bpe` 的预分词与 merge 逻辑。
