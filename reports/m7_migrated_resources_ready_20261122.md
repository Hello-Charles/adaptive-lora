# M7 迁移后资源核对与训练准备阻塞（2026-11-22）

面向项目维护者与实验执行者。当前状态：**MIGRATED_RESOURCES_READ_ONLY_CHECK_COMPLETE / DEPLOYMENT_BLOCKED_BY_TOOL_PERMISSION**。用户已自行拷贝资源，并要求“检查无误后准备启动训练”；本轮按准备到可启动状态解释，未将其作为付费GPU正式启动授权。

## 访问、迁移状态与硬件

使用已有专用密钥，连接 `connect.cqa1.seetacloud.com:48898`（本地 `autodl` alias覆盖端口），始终启用BatchMode及StrictHostKeyChecking；未访问旧端口或修改SSH配置。

- 主机：`autodl-container-5f5c489a58-6525e5f4`。
- 资源盘点UTC：`2026-11-22T05:37:44Z`。
- 数据盘50G总量，约22G已用、29G可用；这不是完整目录逐字节迁移核验。
- 原venv解释器、audit、prepared manifest、真实N250 selection、comparison均已存在；原venv的python仍链接 `/root/miniconda3/bin/python`，本轮已通过此解释器执行标准库元数据核对。
- GPU实际报告 `NVIDIA vGPU-48GB`，可见总显存24564 MiB、查询时已用0 MiB、驱动580.76.05。不能根据此名称认定物理GPU SKU或等同旧RTX4090；新旧硬件成本/性能不是受控同硬件对照。
- 新部署根 `/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01` 及上传目录 `/root/autodl-tmp/m7-batch256-upload-20261122-01` 在核对时均不存在。

## 已完成的只读一致性核对

| 对象 | 实际检查与结果 |
|---|---|
| 模型 | 3,087,467,144 bytes；完整SHA256 `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796` 匹配固定配置 |
| 首轮协议配置 | 文件SHA256 `e5e8dad366dc26198d41c9a0ffad3715a30a0c020a4146b02d3e77cb17e3c87f` 匹配 |
| 首轮运行profile | 文件SHA256 `19dd4359f688b8d6de7db4a59cf90de2a3b022ac7feb7604d69b1c926a4e211d` 匹配 |
| audit/audit.json | 文件SHA256 `840fba0ca65d436587c6941b89e066689682c73bbcff8be6cd179c0eb69202f9` 匹配 |
| 首轮prepared | 完成标记、来源commit15d9777、10000/250/7500计数符合；清单中4个实际文件的长度与完整SHA256逐一匹配 |
| 首轮校准 | selection绑定prepared manifest；N250/28层/8个选择项；calibration.private.json的SHA256匹配selection；summary完成标记及selection文件SHA256一致；原始概率JSONL存在 |
| 首轮三方法 | 三个result均训练完成，identity.json与result内identity相同，游标epoch4/next_micro_batch0/global_step468；accumulation8、base_fingerprint及selection绑定一致；三份metrics均完成、各7500条 |
| 首轮comparison | FORMAL_COMPARISON_COMPLETE标记存在 |
| 环境 | 当前解释器及5项依赖元数据与prepared和三方法训练/评估记录逐项一致 |

环境实际返回：Python3.12.3、torch2.6.0+cu124、Transformers5.22.2、PEFT0.21.2、NumPy2.5.4、safetensors0.8.0。

只读脚本通过SSH标准输入交给既有解释器 `-I -` 执行，仅使用标准库；不导入项目或深度学习库，不加载模型、初始化CUDA或重算概率/重要性/评分。输出为 `MIGRATED_RESOURCES_READ_ONLY_CHECK_COMPLETE`，并明确 `deployment_executed=false`、`tests_executed=false`、`model_loaded=false`、`gpu_started=false`。

**核对边界**：未检查整盘每个文件或全部依赖二进制/导入能力；未独立重评分或重算校准；JSONL只检查存在性，不声称其全部字节独立验证。未实际调用新m7_reuse的完整来源检查，完整来源快照、实际层集合、实现指纹等仍由后续正式prepare/reuse和训练保护验证。哈希匹配不是独立来源认证、正确性证明或预训练污染排除。

## 源码部署的工具权限阻塞

拟上传本地五项离线交付文件，固定源码仍为 `f3fc5d2297ecb17335d158a09078a42f10205158`，bundle714,858 bytes。计划通过本地tar流传入新空目录，核对SHA256SUMS，再执行 `bash deploy_m7_batch256.sh prepare`；不运行start。

1. 首次上传/prepare组合命令被工具自动权限层以Data Exfiltration拒绝：完整可达Git历史传至外部SSH主机。
2. 问答中用户明确批准“传输与CPU准备”，范围为该新主机、新目录、固定SHA部署及prepare/reuse-calibration，不启动GPU、不覆盖旧文件。
3. 在该明确授权后再次提交同一命令，仍被自动权限层拒绝，理由明确为此类完整Git历史传输不能由auto mode中的用户确认放行。
4. 用户随后再次回复“允许，继续”，第三次提交仍在执行前被同一自动权限层硬性拒绝；用户业务授权已充分，不再要求重复同一确认。
5. 三次命令均未执行，没有传输、mkdir、解包、部署或prepare执行。未尝试其他通道绕过，没有修改安全配置。建议用户从本机终端手动上传完整交付目录一次，然后由助手继续校验和CPU准备。

需要用户在工具权限界面允许本次传输或采用可人工审批该命令的权限模式后才能继续；也可由用户自行安全上传已制作的五项文件。本报告不把“用户批准”写成“工具允许”，不把“资源核对成功”写成“CPU准备已完成”。

## 执行与状态

实际成功执行：SSH资源路径/空间/GPU查询、`stat -L`、模型 `sha256sum`，以及上述标准库只读核对。完整stdout/stderr保留在会话工具记录，本文件是结果摘要，不声称另有完整独立终端日志。

- **PASS**：上述迁移资源只读核对，范围见表。
- **BLOCKED / NOT EXECUTED**：源码上传及部署/prepare命令，三次工具拒绝，不能记为远端命令执行失败或已部署。
- **NOT RUN（用户要求）**：单测、N1、pilot、独立结果复算、额外数值诊断、GPU恢复对照。
- **NOT RUN**：正式CPU prepare/reuse-calibration、新训练、新评估、新汇总；没有新prepared.ok、selection、checkpoint或分数。

本轮只记载资源与权限状态，不修改算法或冻结配置、不下载/安装/升级、不公开push、不自动关机，不重新读取论文PDF或新增论文事实。batch256仍按既定micro8/accumulation32、3epochs、117步/方法、39步checkpoint准备，作者batch口径及新硬件差异局限不变。

## 下一步（未执行）

工具权限允许后：传入完整离线交付目录 → 校验 → 固定源码部署 → CPU prepare/reuse-calibration，任何来源不一致即停，旧来源保持只读。成功后再报告可启动状态；正式GPU三方法训练与全量评估须用户明确启动，不能把本轮CPU准备授权扩大为GPU授权。
