# Cosmos Policy + LIBERO 云端续做记录

更新时间：2026-12-14。Cosmos Policy + LIBERO 的任务 0 和任务 1 各完成前 10 个默认初始状态的闭环评测，均为 10/10 成功，耗时分别为 924 秒和 840 秒；这仍不是整个 `libero_10` 的基准成功率。旧计划见 [Stage2_Cosmos复现执行计划.md](Stage2_Cosmos复现执行计划.md)，其中较早的环境状态以本记录为准。

## 已验证

- 魔搭 DSW-GPU 实例曾提供 NVIDIA A10（23028 MiB）、Ubuntu 22.04；`/mnt/workspace` 是持久化目录。实例是否仍在运行，下次重新确认。
- 官方仓库位于 `/mnt/workspace/cosmos-policy`，当时记录的 commit 为 `18a2accadf4e7a3531e56754102af5a24d2316da`。独立 `.venv` 使用 Python 3.10.18、PyTorch `2.7.0+cu128`，`torch.cuda.is_available()` 返回 `True`。不要把 CogVideoX notebook 的 Python 环境与这个 `.venv` 混用。
- LIBERO 检查点、数据统计和 T5 embedding 缓存位于 `/mnt/workspace/cosmos-policy-checkpoint/`。拆分上传的检查点已重新拼接，并通过当时保存的 `SHA256SUMS` 校验；这不是对 NVIDIA 官方哈希的独立验证。
- `LIBERO_CONFIG_PATH=/mnt/workspace/libero-config` 已初始化，LIBERO 和 Cosmos Policy 相关模块导入成功。
- 云端镜像的 Ubuntu 阿里源返回 403；使用临时 `/tmp/cosmos-ubuntu.list` 指向华为 HTTPS 源后，安装了 `libosmesa6`。`MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` 下，64x64 的 MuJoCo `GLContext` 创建和释放成功。这验证了软件渲染入口，还没有验证完整 LIBERO rollout。`/tmp` 与系统安装的包在实例重建后可能消失。
- 从魔搭镜像 `nv-community/Cosmos-Predict2-2B-Video2World` 只下载了 `tokenizer/tokenizer.pth`，路径：`/mnt/workspace/model-cache/models/nv-community--Cosmos-Predict2-2B-Video2World/snapshots/master/tokenizer/tokenizer.pth`。其 SHA-256 为 `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`，与 NVIDIA 官方 Hugging Face 文件页显示的值一致。
- 2026-12-14 在 A10 上加载本地 LIBERO 检查点，完成一次 `get_action` 单步预测。输出 `ACTIONS: (16, 7) finite: True`、`VALUE: 0.06342580914497375`、`PEAK_CUDA_GIB: 7.59`、`QUICKSTART_OK`。动作首行是 `[-0.0036523304879665375, -0.06964512169361115, 0.0014623627066612244, -0.0010787566749108635, -1.0415911674499512e-05, -0.017873760843798436, -0.9980772733688354]`。终端末尾的 `swigvarlink` DeprecationWarning 不影响这次成功返回。
- Mac 下载的 `jadechoghari/libero-assets` 已上传并解压到 `/mnt/workspace/libero-assets`，上传包 SHA-256 为 `806c9bf01384683968c337c80785d609aa87e18b4b797fd35e2bfe033301790b`。`/mnt/workspace/libero-config/config.yaml` 的 `assets` 已指向该目录；安装包原先缺失的 `libero/libero/assets` 路径已链接到该目录。当前 CPU 实例安装了 `libosmesa6`，`MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` 下得到 `OSMESA_OK`。
- 在 CPU 实例上，`libero_10` 第 0 个任务已成功创建、`env.reset()` 返回 `(256, 256, 3)` 图像、dummy action 后得到 `ENV_STEP_OK`。官方使用的 `suite.get_task_init_states(0)` 返回 50 个状态；`env.reset()`、`env.set_init_state(states[0])` 和 dummy action 后得到 `OFFICIAL_RESET_PATH_OK`。任务描述为 `put both the alphabet soup and the tomato sauce in the basket`。`robosuite` private macro 提示不影响运行。
- 同一 CPU 实例调用官方 `prepare_observation(..., flip_images=True)` 得到 `primary_image` 和 `wrist_image` 均为 `(256, 256, 3)`、`uint8`，`proprio` 为 `(9,)`、`float64`；三者均为有限值，输出 `MODEL_INPUT_OK`。CPU 镜像的 `No CUDA runtime is found` 与这次 CPU 预处理无关。

## 仍需验证

任务 0 和任务 1 的默认初始状态 0–9 各完成 10 次闭环评测，均为 10/10 成功；**尚未完成整个 `libero_10` 任务组的成功率统计或与官方基线的同条件对比**。`/mnt/workspace/cosmos-policy-quickstart/` 只有 `actions.npy`（约 1 KiB）；后来的单任务评测另行保存了回放 MP4。

先前缺失的 `assets/scenes/libero_living_room_tabletop_base_style.xml` 已由本地素材包解决。测试代码曾调用 `env.get_observation()`，但当前安装的 `OffScreenRenderEnv` 无此方法；已改为接收 `env.reset()` 的返回值。官方评测在默认初始状态分支会传入 `initial_state`，并使用 `env.set_init_state(initial_state)`，当前已单独验证该路径。不要仅因测试代码的错误就修改官方评测脚本。

此前遇到的 `LocalEntryNotFoundError` 是全量导入实验配置时访问无关的 ALOHA URI；本地 resolver 仅为已核对的 URI 提供本地路径，让配置注册通过。随后还修正了两个样例调用错误：配置名应为 `cosmos_predict2_2b_480p_libero__inference_only`（`libero` 后双下划线），`get_action` 的第五个位置参数应直接是任务文本或 embedding，不能额外传 `t5_cache`。这些是样例脚本问题，不是权重损坏。

## 故障与解决

官方观察预处理已在 CPU 上验证，四个本地文件（LIBERO 检查点、统计、T5 embedding、视频 tokenizer）存在，仓库仍是 `18a2accadf4e7a3531e56754102af5a24d2316da`。Mac 项目的 [cosmos_libero_one_task.py](../cosmos_libero_one_task.py) 已上传到 `/mnt/workspace/cosmos_libero_one_task.py` 并在 A10 运行 `chunk` 与 `episode`。脚本只暴露 `libero_10` 的第 0 个任务给官方评测入口；`chunk` 模式将策略步数暂限为 16（另加官方的 10 步稳定阶段）。官方原始评测入口会遍历整个任务组，`--num_trials_per_task 1` 仍是每个任务 1 次，不能当作单任务测试。

首次上传的云端脚本位于仓库外，未带 `PYTHONPATH` 时导入 `cosmos_policy` 失败；Mac 版已补 `sys.path`，云端旧版可在命令前加 `PYTHONPATH=/mnt/workspace/cosmos-policy`。第二次 CPU `preflight` 在导入完整模型配置时触发 `flash_attn_2 not available`；这不能单凭 CPU 镜像推断 A10 不可用，Mac 版已移除 CPU 配置导入。云端旧版仍需跳过这段，或重传新版后再做 CPU 预检。此前 A10 quickstart 已完成模型加载与单步预测。
用户随后重新上传了新版脚本。CPU 直接检查确认第 0 个任务文本 `put both the alphabet soup and the tomato sauce in the basket` 命中本地 T5 embedding 缓存，且同一个 `.venv` 装有 `flash_attn 2.7.3+cu128.torch27`。下一步应先在 A10 实例检查 CUDA、FlashAttention 可用性和 OSMesa，再运行新版脚本的 `chunk` 模式；暂不运行完整 `episode`。
2026-12-14 新 A10 实例（`dsw-2511545-6d8c867b66-clw6h`）确认 `torch.cuda.is_available()` 和 `is_flash_attn_2_available()` 均为 `True`，但 OSMesa `GLContext` 因 `OpenGL.raw.GL` 无可用 `glGetError` 失败。用户随后启动 `chunk`，也在导入 MuJoCo 时遇到同一错误，尚未加载模型或执行环境动作。下一步先检查持久化 `/mnt/workspace/osmesa-apt-cache` 是否保留 `libosmesa6` 的 `.deb`，在 A10 容器中恢复并得到 `OSMESA_OK` 后才重试 `chunk`。
同一 A10 实例从 `/mnt/workspace/osmesa-apt-cache/libosmesa6_23.2.1-1ubuntu3.1~22.04.4_amd64.deb` 安装 `libosmesa6` 后得到 `OSMESA_OK`。重跑 `chunk` 成功：T5 embedding 加载到 `cuda:0`，本地模型和 tokenizer 加载，`_IncompatibleKeys(missing_keys=[], unexpected_keys=[], incorrect_shapes=[])`；第 0 个任务在 t=10 查询一次动作，耗时 6.372 秒，随后 t=10 至 t=25 执行 16 个 7 维动作。无 `Episode error`，保存普通回放与带未来图像的回放 MP4，终端以 `FINISHED chunk; SUCCESS_RATE 0.0` 结束。这里的 0% 是截断到 16 个策略步的单次结果，不代表完整 LIBERO 成功率。
随后在同一实例运行 `episode` 模式，官方 LIBERO 第 0 个任务默认初始状态第 0 条的完整回合返回 `Success: True`、`Total episodes: 1`、`Overall success rate: 1.0000`、`FINISHED episode; SUCCESS_RATE 1.0`。保存了普通回放 `./rollouts/2026_12_14/2026_12_14-19_22_39--episode=1--success=True--task=put_both_the_alphabet_soup_and_the_tomat.mp4` 和带未来图像回放 `./rollouts/2026_12_14/2026_12_14-19_22_39--with_future_img--episode=1--success=True--task=put_both_the_alphabet_soup_and_the_.mp4`。日志筛选结果没有 `Episode error`。这是 1 个任务的 1 次成功，不等于整个 `libero_10` 任务组的 100% 成功率；回放内容和文件完整性尚待人工检查。之后可选定更大样本逐步评测，并在记录中明确任务数、episode 数、初始状态和是否与官方设置一致。
在后续 CPU 实例（`dsw-2511626-66f8d56787-6kjtj`）确认两份 MP4 均保存在 `/mnt/workspace/cosmos-policy/rollouts/2026_12_14/`：普通回放 126 KiB，带未来图像回放 468 KiB。普通回放 `ffprobe` 显示 256×256、269 帧、8.966667 秒。文件和视频流存在，但还需视觉检查机器人是否按任务完成操作。
用户将四份 MP4 下载到 Mac 后，已视觉检查：完整回放约 3–5 秒机械臂搬起蓝色罐头并放到篮内，约 7.5–8.8 秒将红绿罐头移至篮内；最后画面夹爪仍贴着第二件物品，未完整展示松手后的状态，因此以 LIBERO 环境 `Success: True` 为正式成功判定，不将画面解释为额外的物理抓放验证。带未来图像视频依次分栏为真实腕部画面、预测腕部画面、真实主视角画面、预测未来主视角画面；预测列不是实际执行结果。截断 `chunk` 回放仅 0.533333 秒、16 帧，停在接近物品阶段，其 `Success: False` 不表明完整策略失败。

## 下一步

小规模 L2 的两任务日志已核验并归档；下一步不必默认继续占用 A10，可先补第二阶段剩余学习与文档记录。若以后决定扩到炉灶、抽屉等不同任务，每次报告都注明任务数、episode 数、初始状态和推理配置；不要将 20/20 写成 `libero_10` 基准成功率。`/mnt/workspace` 持久化，回放与日志核验不需要继续占用 A10。实例重建后先确认系统包 `libosmesa6` 是否仍在，缺失时优先使用持久化的 `.deb` 恢复：

2026-12-14 本地脚本已增加 `episode --episodes N`（`1 <= N <= 50`）；官方评测在 `initial_states_path="DEFAULT"` 时按 `episode_idx` 取初始状态，因此 `--episodes 10` 对应任务 0 的状态 0–9。模型在同一次评测中加载一次。脚本的命令行帮助与越界检查已在 Mac 验证。新版已上传云端；CPU `preflight --episodes 10` 返回四个 `FILE_OK`、任务文本缓存命中、`INIT_STATES 50` 和 `CPU_PREFLIGHT_OK`。随后在 A10 上运行 `episode --episodes 10`：用户贴出的终端结果为 `Total episodes: 10`、`Total successes: 10`、`Overall success rate: 1.0000`、`FINISHED episode; SUCCESS_RATE 1.0`、`EXIT_CODE=0 WALL_SECONDS=924`。平均每回合 92.4 秒（含一次模型加载和记录开销摊销），但各回合时长与日志尚待核验。正式日志路径为 `/mnt/workspace/cosmos-policy-one-task/task0-n10.log`，尚未下载到 Mac。此样本是单任务小规模 L2，不能和官方 10 任务 × 50 回合的成功率直接比较；下一步先停止 A10，再离线核验日志与回放，然后决定是否扩到其他任务。

用户已从持久化日志核对 `MODE episode; TASKS 1; EPISODES_PER_TASK 10; DEFAULT_INIT_STATE_INDICES 0..9`、10 条 `Success: True` 及最终 10/10。为先扩任务覆盖，本地脚本随后增加 `--task-id 0..9`，默认仍是 0；选定其他任务时单任务包装器把官方内部任务索引 0 映射到指定原始任务，日志标明 `SOURCE_TASK_ID`。本地当时只通过语法、帮助和越界检查，后续云端预检结果见下一段。

用户随后上传了支持 `--task-id` 的新版脚本，并在云端 CPU 实例运行 `preflight --task-id 1 --episodes 10`：四个文件均 `FILE_OK`，输出 `SOURCE_TASK_ID 1`、任务文本 `put both the cream cheese box and the butter in the basket`、`INIT_STATES 50`、`CPU_PREFLIGHT_OK`。之后在 A10 上运行 `episode --task-id 1 --episodes 10`，终端输出 `Total episodes: 10`、`Total successes: 10`、`Overall success rate: 1.0000`、`FINISHED episode; SUCCESS_RATE 1.0`、`EXIT_CODE=0 WALL_SECONDS=840`。日志路径为 `/mnt/workspace/cosmos-policy-one-task/task1-n10.log`；用户之后在持久化日志中核对 `SOURCE_TASK_ID 1`、状态索引 0–9、10 条 `Success: True` 及最终 10/10。两次 10 回合总计 1764 秒，平均每回合 88.2 秒（含模型加载等开销），不能据此直接外推所有任务。任务 1 回放尚未下载到 Mac；日志后续已归档，见下一段。

两份日志后来打包下载并复制到项目内的 [cosmos-policy-l2-logs.tar.gz](../artifacts/cosmos_policy/cosmos-policy-l2-logs.tar.gz)，压缩包约 130 KiB，SHA-256 为 `0ba77609f26dacdd50c55bb4ba9028577b40e8b8bb8533c3da0cbffb3139798d`。归档只含 `task0-n10.log`（366167 字节）和 `task1-n10.log`（349657 字节）；直接从压缩包读取后，两份日志各有 10 条 `Success: True`、10/10 最终汇总和 20 条视频保存记录，未匹配到 episode 错误、Traceback 或 CUDA OOM。这个哈希是 Mac 下载文件与项目副本的一致性校验，未与云端源文件的独立哈希比较。视频保存记录不等于已下载或逐帧核验全部 20 回合回放。

2026-12-15 为释放 Mac 磁盘空间，删除了本机下载目录中的 Cosmos Policy 检查点和上传分片。删除前核对原始文件与分片拼接的 SHA-256 均为 `8818528d8c9150cda0ddf8c711b0f221b21dac8ac379bd26d5690235954d33e2`；两份本地副本合计约 7.4 GB。Mac 可用空间从约 12 GiB 增至 19 GiB。配置、T5 embedding 缓存、代码和日志均保留；**未操作云端 `/mnt/workspace` 中的权重**，之后若要在 Mac 重新部署，需要重新获取检查点。

```bash
cd /mnt/workspace/cosmos-policy
git rev-parse HEAD
ls -lh /mnt/workspace/cosmos-policy-checkpoint/
ls -lh /mnt/workspace/cosmos-policy-quickstart/
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa .venv/bin/python -c "import mujoco; c=mujoco.GLContext(64,64); c.make_current(); print('OSMesa OK'); c.free()"
```

单步预测是环境部署前的检查；完整 episode 的成功/失败、日志及回放才是闭环评测证据。

## 云端费用提醒

本次记录只写入 Mac 项目，没有关闭魔搭实例。若 A10 实例仍显示运行中，需要在魔搭界面由用户停止，以免继续占用时长或产生费用。
