# M7 新克隆实例只读盘点（2026-11-22）

面向项目维护者与实验执行者。状态：**BLOCKED_CLONED_DATA_RESOURCES_MISSING**。新SSH入口可以认证，但原实验资源在既定路径下不存在；未传包、部署、安装、下载、测试或启动模型/GPU计算，未修改远端SSH配置或关机。

## 访问与操作范围

- 用户提供的新入口：`ssh -p 48898 root@connect.cqa1.seetacloud.com`。
- 直接使用主机名的首次BatchMode连接返回 `Permission denied (publickey,password)`，退出255；未执行远端命令。
- 只读本地SSH配置发现 `autodl` alias指定了原有专用密钥，随后用 `ssh -p 48898 ... autodl` 覆盖旧端口、复用原密钥，认证成功；不需要用户发送密码/私钥，不改本地SSH配置。
- 全部连接使用 `BatchMode=yes`、`StrictHostKeyChecking=yes`、`ConnectTimeout=15`；未禁用主机身份核验。
- 成功远端主机：`autodl-container-5f5c489a58-6525e5f4`；末次盘点UTC：`2026-11-22T05:21:55Z`。

## 实际只读结果

| 项目 | 实际返回 |
|---|---|
| GPU名称 | `NVIDIA vGPU-48GB` |
| 可见总显存 | 24564 MiB |
| 已用显存 | 0 MiB（首轮查询时） |
| 驱动 | 580.76.05 |
| `/` | overlay，30G总量，约53M已用 |
| `/root/autodl-tmp` | `/dev/md127`，50G总量，约50G可用 |
| 数据盘顶层 | 仅观察到平台 `.autodl` 目录，无原实验目录 |

GPU名称与原实验记录的RTX4090不同，名称含48GB但本实例可见显存约24GB；不推断其物理SKU、性能或与旧硬件等价。须用户确认所选新硬件，后续如运行应如实记录硬件变化及成本比较局限。

既定资源路径检查均ABSENT：

- `/root/autodl-tmp/adaptive-lora-m7-20261115-02/venv/bin/python`
- `/root/autodl-tmp/adaptive-lora-m7-data-20261115-04/audit/audit.json`
- `/root/autodl-tmp/adaptive-lora-m7-data-20261115-04/models/qwen25_1_5b_8faed761/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323/model.safetensors`
- `/root/autodl-tmp/adaptive-lora-m7-pretraining-20261116-01/formal-ready-01/work/prepared/manifest.json`
- `/root/autodl-tmp/adaptive-lora-m7-pretraining-20261116-01/formal-ready-01/work/calibration/selection.json`
- `/root/autodl-tmp/adaptive-lora-m7-pretraining-20261116-01/formal-ready-01/work/comparison/summary.json`
- 新部署目标 `/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01`

另外只读查看 `/root/autodl-fs`、`/root/adaptive-lora`、`/opt/adaptive-lora`、`/workspace`、`/data`，均不存在。这不是对整机所有路径的穷举搜索，也不证明旧实例数据丢失；只证明新实例既定路径及上述候选位置没有原资源。未访问旧实例，克隆是否包含数据盘及旧实例存储是否保留，仍需用户/平台确认。

## 命令与结论范围

通过SSH分别执行 `hostname`、`nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader`、`df -h`、指定路径 `test -e`、数据盘顶层 `ls -la`、候选目录存在性检查和 `date -u`。完整stdout/stderr在会话工具记录，本文件保存结果摘要，不声称有额外独立日志文件。

- PASS：复用既有密钥在新端口认证，完成上述只读资源盘点。
- FAIL：首次未指定专用密钥的连接；上述预期资源存在性不满足。
- NOT RUN：代码/协议测试、N1、pilot、模型加载、prepare/reuse-calibration、训练、评估。资源盘点不作为算法测试PASS。

## 阻塞与推荐下一步（未执行）

优先迁移旧实例数据盘而不是重建环境、重新下载或重跑校准。需要用户确认旧实例及 `/root/autodl-tmp` 是否保留；如需要付费启动旧机或进行私有资源传输，应先获明确授权与有效旧SSH入口。平台若支持数据盘复制/迁移，可由用户先操作；不能假定具体产品功能或克隆行为。

迁移应保留路径、权限和环境内部链接，至少包含以下三棵原资源树：

1. `/root/autodl-tmp/adaptive-lora-m7-20261115-02/`（既有venv及关联资源）。
2. `/root/autodl-tmp/adaptive-lora-m7-data-20261115-04/`（原始数据、审计和固定模型）。
3. `/root/autodl-tmp/adaptive-lora-m7-pretraining-20261116-01/formal-ready-01/`（原repo、prepared、真实校准、三方法训练/评估与comparison）。

本地小型源码包仍为 `f3fc5d2297ecb17335d158a09078a42f10205158`，不是上述私有资源的备份。来源不齐不能伪造selection或用新抽样替代。未读取/更新论文算法，本轮不改变既定batch256实验设计；原作者batch口径与新旧硬件非等价等局限继续保留。GPU训练及全量评估仍需用户另行明确启动授权。

## 用户授权迁移后的实际尝试（2026-11-22）

用户随后明确要求“迁移旧数据盘”。本轮按保留旧盘、只复制到新路径的方式准备迁移，不将此授权延伸为删除旧资源、启动付费旧实例或正式训练授权。

- 来源：用既有密钥尝试 `ssh -p 10468 -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 autodl`，返回 `Connection refused`，退出255。没有认证到旧主机，来源目录/大小盘点也未执行；不能断定是关机、端口变化还是实例释放。
- 目标：新端口48898仍可认证；目标数据盘50G可用，三棵待迁移资源的目标根均ABSENT，tar与sha256sum已存在。只做路径/空间查询，不运行测试或安装。
- 当前状态：**BLOCKED_SOURCE_SSH_REFUSED**。未执行任何传输，未创建迁移目录，未覆盖或删除任何文件，未启动旧实例或GPU实验。
- 需要用户：在平台确认旧实例状态；若已关闭，决定是否启动以便迁移，并提供开机后的当前SSH入口（端口可能变化）。连接可用后沿用本次迁移授权继续，无需用户手工复制数据。
