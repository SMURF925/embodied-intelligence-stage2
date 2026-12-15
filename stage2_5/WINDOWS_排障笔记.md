# 具身智能项目 Windows 排障笔记

记录日期：2026-12-02

配套文档：`stage2_5/WINDOWS_启动与交接清单.md`（仓库内版本）；本笔记记录 2026-12-02 在 Windows 上排查 git 拉取故障的实测过程

## 结论

`git pull --ff-only origin main` 报 `SEC_E_NO_CREDENTIALS` 不是 GitHub 账号、令牌或代理的问题，而是三层故障叠加：

| # | 层 | 实际原因 | 处置 |
| --- | --- | --- | --- |
| ① | 路径 | `D:\具身智能` 不是仓库，工作树在子目录 | 进 `D:\具身智能\embodied-intelligence-stage1` 执行 |
| ② | 文件权限 | `D:\具身智能` 缺“取得所有权”，DSH 无法设置工作区写权限，命令起不来 | 备份后补当前用户完全控制，重读验证 |
| ③ | 沙箱 | 沙箱阻断 schannel 取凭据；`SEC_E_NO_CREDENTIALS` 由它产生 | 网络类 git 操作放到沙箱外（完全权限）执行 |

最终状态：`HEAD` = `origin/main` = `d321acb1fb890c3d904d1cdae1ef3ae02b550dd1`，工作区干净，`pull` 输出 `Already up to date.`。

## 环境事实（2026-12-02 实测）

| 项目 | 实测值 |
| --- | --- |
| Git | `git version 2.55.0.windows.2` |
| 仓库根 | `D:\具身智能\embodied-intelligence-stage1` |
| 远程 | `https://github.com/SMURF925/embodied-intelligence-stage1.git` |
| 分支与提交 | `main` = `d321acb`，跟踪 `origin/main` |
| GitHub 账号 | `gh` 已登录 `SMURF925`（keyring），scopes 含 `repo`、`workflow` |
| TLS 后端 | `http.sslbackend=schannel`（系统级 gitconfig） |
| GitHub 代理 | `http.https://github.com.proxy=socks5h://127.0.0.1:5180`，**可用，勿删** |
| 凭据 helper | 系统 `manager`；github.com 被覆盖为 `!'C:\Program Files\GitHub CLI\gh.exe' auth git-credential` |
| 环境代理变量 | `http_proxy` / `https_proxy` = `http://127.0.0.1:5188`，`NODE_USE_ENV_PROXY=1` |

## 关键证据：环境对照实验

同一个请求，只改执行环境，结论一目了然：

| 环境 | 命令 | 结果 |
| --- | --- | --- |
| DSH 沙箱内 | `curl.exe https://github.com` | `schannel: AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS (0x8009030E)` |
| 沙箱外 | 同一条命令 | `http=200 tls=0` |
| DSH 沙箱内 | `git ... ls-remote origin` | `sh.exe: *** fatal error - couldn't create signal pipe, Win32 error 5` |

解读：

- 沙箱外 `http=200` 证明 Windows TLS 栈、证书链、代理链路全部正常，错误是沙箱造成的。
- `AcquireCredentialsHandle` 是 schannel **握手前**取凭据的调用，失败与 GitHub 是否可达无关。
- `signal pipe` 报错是沙箱禁止子进程建管道；GitHub 的凭据 helper 是 `!` 开头的 shell 命令，一调用就崩，于是退化成本文里的 `could not read Username`。

## 诊断方法（六步，可复用）

1. **先复现，不先改配置。** 第一条命令取证（`remote -v`、`branch -vv`、`config --list --show-origin`），确认失败点再动手。
2. **先确认“是不是仓库、是哪个仓库”。** 永远先跑 `git rev-parse --show-toplevel`；cwd 不等于仓库根是最常见的误判来源。
3. **按层拆分失败。** “命令起不来”（权限/沙箱）与“命令跑起来后失败”（网络/TLS）是两类问题，混在一起排查必然误判。
4. **用独立工具交叉验证报错层。** git 只说“连不上”；`curl.exe` 直接给出 `schannel: AcquireCredentialsHandle failed`，把责任从账号/代理转到本地 TLS。
5. **二分环境，区分“系统坏”与“限制坏”。** 同一条命令沙箱内失败、沙箱外成功，是决定性实验，胜过读任何日志。
6. **区分配置优先级。** `--show-origin` 能看出系统级、用户级、仓库级、URL 级的层次；本例 URL 级把 `manager` 覆盖成了 gh 的 shell 包装，不看来源就会误判为“没装凭据管理器”。

## 处置与验证

**文件权限**：单次诊断+修复，`-AllowRoot` 把改动严格限定在 `D:\具身智能` 及其子树；改动前写 JSON 备份与独立还原脚本，改动后重读 DACL 验证，最后重跑原本失败的操作确认。只有验证记录算数。

```text
修复前 writeOwner=False → 修复后 writeOwner=True（已验证）
修复动作范围：仅 D:\具身智能 上一处授权，未改文件内容与所有者
```

**完成 pull**：沙箱外执行，两条命令 exit 均为 0。

```powershell
git -C "D:\具身智能\embodied-intelligence-stage1" fetch --prune origin
git -C "D:\具身智能\embodied-intelligence-stage1" pull --ff-only origin main
```

**验收**：

| 检查 | 结果 |
| --- | --- |
| `rev-parse HEAD` 与 `rev-parse origin/main` | 同为 `d321acb1fb890c3d904d1cdae1ef3ae02b550dd1` |
| `pull --ff-only` | `Already up to date.`，exit 0 |
| `status --porcelain` | 0 行 |
| `stash list` | 空 |

## 回滚

权限改动可随时还原：

```powershell
pwsh -NoProfile -File 'D:\dsh-acl-recovery\acl-backup-e51225053e334a1b9d64496550ca1a83.json.ps1' -Path 'D:\具身智能' -AllowRoot 'D:\具身智能' -Restore 'D:\dsh-acl-recovery\acl-backup-e51225053e334a1b9d64496550ca1a83.json'
```

完整诊断记录：`D:\dsh-acl-recovery\acl-report-3af90973291a4903b98200f9edb3893e.jsonl`

## 未改动清单

排查中刻意**没有**做这些事，避免留下后患：

- 未修改 git 全局配置（`sslBackend`、credential helper 保持原样）
- 未删除或修改 `socks5h://127.0.0.1:5180` 代理配置（实测可用，fetch 正是走它成功）
- 未写明文 token 文件、未导入证书、未关闭 `sslVerify`
- 未强制推送、未改写历史

## 下次排障顺序

| 现象 | 先怀疑 | 验证手法 |
| --- | --- | --- |
| 命令无输出，DSH 报 `SetNamedSecurityInfoW` | 工作区文件权限 | 权限诊断修复，勿手改 |
| `SEC_E_NO_CREDENTIALS` / `AcquireCredentialsHandle` | 本地 TLS 或沙箱，**不是**账号 | 同一条 `curl` 沙箱内外对照 |
| `couldn't create signal pipe` | 沙箱禁管道 + shell 型 helper | 换非 shell 凭据来源，或沙箱外执行 |
| `could not read Username` | 凭据 helper 未生效（常被上位报错掩盖） | `gh auth status` + `--show-origin` 看 helper 链 |
| `Connection refused` + 端口 | 代理进程未启动 | `Test-NetConnection 127.0.0.1 -Port <端口>` |
| `not a git repository` | cwd 不对 | `git rev-parse --show-toplevel` |

## 推送阶段的新故障：schannel 握手失败

提交成功但 `push` 报 `schannel: failed to receive handshake`，直连则报 `Empty reply from server`；而同一时刻 `curl https://github.com` 走 schannel 返回 200，两个代理端口也都在监听。三条路径对照后确认问题只在 schannel 后端本身：

| 方式 | 结果 |
| --- | --- |
| schannel + 直连 | `Empty reply from server` |
| schannel + 代理 5180 / 5188 | `failed to receive handshake` |
| openssl + 任意路径 | `d321acb..17a4d7e  main -> main` |

处置：按仓库固化 openssl 后端，不动全局配置。

```powershell
git config http.sslBackend openssl
```

代价：openssl 不读 Windows 证书存储，将来若接入 TLS 拦截代理会校验失败，届时用 `git config --unset http.sslBackend` 撤回即可。

## 规则

- 网络类 git 操作（`pull` / `push` / `fetch` / `clone` / `ls-remote`）在 DSH 会话内需要**完全权限**执行，否则会撞上沙箱的 TLS 与管道限制。
- 文件**编辑**用编辑工具即可，沙箱内能写仓库任意位置。
- 需要写文件的 shell 操作（`git commit`、构建产物、`pytest` 缓存、复制文件）在仓库子目录里会被拒绝，须以完全权限执行。
- 根因：沙箱授权项 `S-1-4-876418167-699693581` 只加在工作区根目录，没有继承到仓库子目录；两次权限修复各自都通过了重读验证，但受限写入依旧被拒，说明卡点在授权继承而非单个目录的权限项。
- 普通 PowerShell 终端不受此限，可直接正常拉取。

## 新会话排障提示

> 继续我的具身智能项目排障。仓库实际路径是 `D:\具身智能\embodied-intelligence-stage1`，`D:\具身智能` 本身不是仓库。`SEC_E_NO_CREDENTIALS` 已确认是 DSH 沙箱限制、不是 GitHub 账号问题：同一 `curl https://github.com` 在沙箱外返回 200。网络类 git 操作请以完全权限执行。全局代理 `socks5h://127.0.0.1:5180` 可用，不要删除。详细证据见 `WINDOWS_排障笔记.md`。
