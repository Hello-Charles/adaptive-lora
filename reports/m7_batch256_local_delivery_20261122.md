# M7 batch256 本地离线交付记录（2026-11-22）

面向项目维护者与实验执行者。本记录仅证明本地源码提交和离线交付完成，不证明远端部署、输入复用、模型计算或论文效果已通过。服务器未连接，未公开push，未下载/安装，未运行实验测试或GPU作业。

## 交付状态与身份

- 状态：`LOCAL_OFFLINE_BUNDLE_COMPLETE`。
- 固定源码：`f3fc5d2297ecb17335d158a09078a42f10205158`；打包时工作树clean。
- 主要实现提交：`d272c864c536f86374f0d88a6d84ba1bc681acc5`。
- 打包修复提交：`f3fc5d2297ecb17335d158a09078a42f10205158`。
- 清单创建时间：`2026-11-22T04:57:02.339920+00:00`。
- 本地交付目录：[.cache/m7-batch256-release-20261122-01/](../.cache/m7-batch256-release-20261122-01/)，被Git忽略，不公开上传。
- 后续交付记录提交只改文档，不替换上述包内源码SHA。服务器部署须以包内 `source_commit.txt` 为准，不能改成浮动分支HEAD。

| 产物 | bytes | SHA256 |
|---|---:|---|
| source.bundle | 714858 | `60d7445101c9a3df90d2e8868770a2ef2b6b34e2e381b238eff874b90f8ac075` |
| source_commit.txt | 41 | `64ff5f2845c5bae3638f7980ef51a0c1b83bbba6d05e4d85766f34da57b00807` |
| deploy_m7_batch256.sh | 5320 | `3b0fda38a1fff82ebf7836f076109ea8b9262fc3143313f1964801f1dec461f1` |

另有 `release.json` 和 `SHA256SUMS`。`release.json` 保存交付文件及11个必要源码文件的身份；`SHA256SUMS` 对三个交付文件和release清单做传输完整性绑定。

**SHA256SUMS 文件自身 SHA256：**

```text
0c279daad3ff78bc51d54295518042a8ce6b914c44a224255764799d378e44e4
```

固定首轮配置/profile的SHA256分别仍为 `e5e8dad366dc26198d41c9a0ffad3715a30a0c020a4146b02d3e77cb17e3c87f` / `19dd4359f688b8d6de7db4a59cf90de2a3b022ac7feb7604d69b1c926a4e211d`。本地打包器已核对提交内字节与reuse pins相同；尚未核对服务器现存文件。

## 实际命令与结果

以下从项目根运行。PASS只表示相应交付操作成功，不是新增算法测试结论。

| 操作 | 结果 | 说明 |
|---|---|---|
| 首次 `git status --short && git diff --check && git diff --stat` | FAIL | Git已恢复执行；diff检查发现PAPER_SPEC中3处行尾空格，退出2，后续stat未执行 |
| 清理行尾空格后 `git diff --check` 与提交前 `git diff --cached --check` | PASS | 只检查源码格式；PAPER_SPEC最终与原HEAD无差异 |
| 显式 `git add` / `git commit` | PASS | 14个实现/配置/文档文件固定为d272c86，未包含数据/权重/凭据路径 |
| 首次执行下面的打包命令（d272c86） | FAIL | `refuse_private_paths` 在无路径根tree上访问 `path.parts[0]`，抛 `IndexError: tuple index out of range`；发生于创建输出目录之前，无部分包 |
| 修正无路径Git对象处理并提交 | PASS | f3fc5d2；只跳过无文件路径对象，命名后代仍接受原路径筛查 |
| 再执行同一打包命令（f3fc5d2） | PASS | 返回LOCAL_OFFLINE_BUNDLE_COMPLETE、上述完整源码SHA及bundle大小 |
| `sha256sum --check --strict SHA256SUMS` | PASS | source.bundle、source_commit.txt、deploy_m7_batch256.sh、release.json四项均OK |
| `git bundle verify` | PASS | 固定HEAD为f3fc5d2；完整历史，Git对象算法sha1，无外部先决提交 |
| 打包及完整性交付检查后 `git status --short` | PASS | 无输出，源码工作树clean；随后才写本交付记录 |

实际打包与完整性命令：

```bash
.venv/Scripts/python.exe -I -X utf8 scripts/build_m7_batch256_bundle.py \
  --output .cache/m7-batch256-release-20261122-01
(cd .cache/m7-batch256-release-20261122-01 && sha256sum --check --strict SHA256SUMS)
git bundle verify .cache/m7-batch256-release-20261122-01/source.bundle
```

命令stdout/stderr保存在本次会话工具记录；本地完整机器清单位于交付目录的release.json，本报告保存关键返回值与失败摘要，不声称另有完整独立运行日志文件。此前 `expor: command not found` 阻塞不再复现；本轮没有修改shell配置，也未确认旧包装错误根因。

## 测试与论文边界

**NOT RUN（用户要求）**：单测、协议CLI试跑、N1、pilot、独立结果复算、数值诊断、GPU续跑对照。没有运行prepare/reuse-calibration、训练或评估。打包、Git及传输文件完整性检查不作为实验测试PASS。

本轮只修复交付工具，未改变校准算法、训练引擎、loss、AMP、prompt或评分实现；未重新读取/渲染论文PDF，不新增论文事实主张。batch256保持既定复现决策：micro8 × accumulation32、3 epochs、none/drop、39步/epoch、117步/方法，复用真实N250与首轮实际层集合；来源缺失或不一致应立即停止。论文Section4.5的64与AppendixC.2四卡256口径仍待消歧，单卡累积不是四卡DDP的逐位重放保证。

完整bundle包含HEAD可达历史；已执行路径级私有资源筛查，文本秘密模式搜索未命中。二者都不是完整秘密审计、来源签名或隐私证明。包只留本地可信存储，不将“可打包”视作“可公开发布”。

## 后续操作（尚未执行）

1. 用户自行启动服务器并明确授权传输/部署；另行明确GPU完整训练与评估及成本授权。
2. 将整个小型交付目录安全传入新的上传目录，不传原始数据或模型，不要求访问GitHub。
3. 经授权使用包内 `deploy_m7_batch256.sh run --execute`：固定SHA落新目录 → CPU输入/校准复用 → Full/Random8/Adaptive8各117步训练、各7500条评估 → 新旧对照汇总。不追加测试或重新校准。
4. 远端目标仍为 `/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01`，当前只是配置字符串。旧资源是否仍存在、环境是否与来源记录一致，须正式读取时核对。
5. 若旧来源缺失、身份不一致或任何阶段失败，保留输出并停止，不自动重试、覆盖、下载、改环境或关机。

本地交付已完成；远端脚本尚未实际执行，无新checkpoint、准确率、计时或显存结果。部署示意、日志路径和恢复边界见[M7协议第6.7节](../M7_PROTOCOL.md#67-本地先交付服务器只执行必要流程2026-11-22)。
