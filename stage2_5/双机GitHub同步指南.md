# Mac 与 Windows 双机 GitHub 同步指南

## 1. 同步什么

通过 GitHub 同步：

- Python 源码和测试；
- Markdown 笔记；
- 配置文件和小型指标；
- 小型图片或必要的视频样例。

不同步：

- `.venv`、Conda 环境；
- `__pycache__`；
- 模型 checkpoint；
- 数据集；
- 大型生成视频和日志。

这些内容已经通过 `.gitignore` 排除一部分。模型和数据只在文档中记录下载地址、版本、文件名和校验值。

## 2. 第一次在 Windows 获取项目

在准备存放项目的目录执行：

```powershell
git clone https://github.com/SMURF925/embodied-intelligence-stage1.git
cd embodied-intelligence-stage1
```

之后 Windows 自己建立 Python/CUDA 环境，不复制 Mac 的 `.venv`。

## 3. 每次换电脑前

先确认当前改动：

```bash
git status
```

完成一个小实验后：

```bash
git add stage2_5
git commit -m "完成 Stage2.5 DayX 实验"
git push origin main
```

不要把未完成的半个文件留在一台电脑上，然后去另一台修改同一文件。

## 4. 到另一台电脑后

在开始编辑前：

```bash
git status
git pull --rebase origin main
```

只有工作区干净时才拉取。若有未提交修改，先完成提交，或明确保存到独立分支，不要直接覆盖。

## 5. 推荐的日常顺序

```text
开始：git pull --rebase
→ 做一个实验
→ 运行测试
→ 更新实验记录
→ git status
→ commit
→ push
→ 再换电脑
```

## 6. 避免冲突的规则

1. 同一时刻只在一台电脑上修改当前 Day 的代码。
2. 一个 Day 至少一个独立 commit。
3. 不使用网盘同时同步整个 Git 仓库目录，避免 `.git` 被两个同步系统争抢。
4. 大实验使用单独分支，例如 `codex/stage25-day09-video`。
5. 合并前先运行当天测试。

## 7. 实验产物过大时

小图片和短日志可提交。大型权重、数据和视频有三种处理方式：

```text
权重/公开数据：记录官方 URL 和版本，不上传
自己的大型实验产物：对象存储或网盘，仅在 Git 中记录索引
确实需要版本控制的大文件：以后再引入 Git LFS
```

当前阶段先不用 Git LFS，避免增加认证和配额复杂度。

## 8. 当前仓库状态

远程仓库已经配置为：

```text
https://github.com/SMURF925/embodied-intelligence-stage1.git
```

目前 Stage 2 后半段和 Stage 2.5 仍有未提交文件。在首次 Windows clone 之前，应先在 Mac 完成一次整理后的 commit 和 push。
