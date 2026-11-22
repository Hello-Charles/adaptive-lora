# Adaptive-LoRA 复现计划

## 当前工作方式（2026-11-22）

用户决定：**不再追加测试，直接准备环境、数据和正式实验代码。** M7不要求单测补齐、N1、pilot、独立结果复算或GPU恢复对照。已有报告留存，未运行的项目不记为通过；NaN/Inf、冻结权重、输入身份和hook异常清理等必要计算保护继续保留。

首轮batch64正式实验已于2026-11-16完成，结果见下方记录。2026-11-22的batch256对照现已完成用户手动上传、固定源码 `f3fc5d2297ecb17335d158a09078a42f10205158` 部署及正式CPU prepare/reuse-calibration。**DATA_PREPARED_NO_MODEL_EXECUTED / FORMAL_CALIBRATION_REUSED（本次校准前向0），三方法各117步训练与各7,500条评估已完成，退出码0，comparison四份产物已生成；实验测试NOT RUN。** 见[运行结果记录](reports/m7_batch256_formal_run_20261122.md)与[部署准备完成记录](reports/m7_batch256_deployed_prepared_20261122.md)。此前三次自动上传权限拒绝仍保留在[历史阻塞记录](reports/m7_migrated_resources_ready_20261122.md)，不改写为成功。实际操作以[M7运行协议](M7_PROTOCOL.md)为准；[首轮profile](configs/m7_formal_autodl.json)与[新对照profile](configs/m7_batch256_autodl.json)明确分开。

## 已完成阶段

| 阶段 | 范围 | 证据 |
|---|---|---|
| M0 | 工程/本地环境准备 | [环境记录](reports/m0_venv_environment.json) |
| M1 | 真实模型模块与返回结构 | [验收](reports/m1_validation.md) |
| M2 | 固定校准输入 | [验收](reports/m2_validation.md) |
| M3 | 独立Attention/MLP zero-ablation | [验收](reports/m3_validation.md) |
| M4 | 0.5B/N30重要性与Top7工程smoke | [验收](reports/m4_validation.md) |
| M5 | 选择性Q/K/V LoRA与短训练/恢复 | [验收](reports/m5_validation.md) |
| M6 | 三方法统一工程smoke | [验收](reports/m6_validation.md) |

上述不是1.5B正式任务结果，不外推正式准确率或GPU性能。

## M7 — 正式实验

目标：Qwen2.5-1.5B/28层、N250、Top8、Q/K/V rank16/alpha32；Full / Random8 / Adaptive8；同一训练与评估协议。

### 已有资源

- [x] 独立Linux venv已安装：Python3.12.3、torch2.6.0+cu124、Transformers5.22.2、PEFT0.21.2；重用，不重新安装。
- [x] 固定1.5B权重与tokenizer已下载，权重字节/LFS哈希与28层结构已有记录。
- [x] 九个数据JSON已下载；训练总体170,420行、固定抽10,000，其内校准250，评估7,500。
- [x] 固定抽样及真实1.5B分词/监督区间/直接输入身份隔离已有记录。
- [x] none/drop已确认：首轮batch64每epoch用9,984条、丢同一批16条；3epochs合计468步/方法。
- [x] 完整组checkpoint、AdamW/GradScaler/RNG与会话游标已有实现。

资源证据：[Linux环境](reports/m7_environment_cpu_20261115.md)、[模型结构](reports/m7_structure_1_5b_20261116.md)、[真实分词](reports/m7_tokenization_1_5b_20261116.md)、[真实装配](reports/m7_real_batch_assembly_20261116.md)。这些不需要重新测试作为前提。

### 首轮准备任务（已完成）

- [x] 精简M7协议和项目协作规则，取消复杂测试前置；冻结论文配置JSON不改。
- [x] 增加正式入口：prepare / calibrate / train / evaluate / summarize，无N1或pilot阶段。
- [x] 增加独立运行配置与启动脚本；默认只显示命令，显式start才使用GPU。
- [x] 将当前正式代码部署到新目录，沿用既有环境/原始数据，不覆盖旧结果。
      源码 15d9777，部署至 formal-ready-01/repo，配置 SHA 19dd4359。
- [x] 直接装配并保存正式训练/校准/评估输入及独立参考文件，不加载模型、不使用GPU。
      状态 DATA_PREPARED_NO_MODEL_EXECUTED；训练10000，校准250，评估7500。

### 正式实验结果（2026-11-16 完成）

- [x] N250校准完成，真实Top8已导出。
- [x] Full28完整3epochs（468步），peak显存18.6GB，训练用时777s。
- [x] Random8完整3epochs（468步），peak显存17.9GB，训练用时692s。
- [x] Adaptive8完整3epochs（468步），peak显存17.9GB，训练用时692s。
- [x] 各方法全7,500条greedy评估，8任务等权宏平均：
      Full28 **73.03%**，Random8 70.14%，Adaptive8 69.95%。
- [x] JSON/CSV比较已生成：work/comparison/summary.json + comparison.csv。

| 方法 | 宏平均 | 可训参数 | boolq | piqa | siqa | hella | wino | ARC-E | ARC-C | obqa |
|---|---|---|---|---|---|---|---|---|---|---|
| Full28 | **73.03%** | 2,981,888 | 62.8 | 78.5 | 69.4 | 81.7 | 62.2 | 86.5 | 70.5 | 72.6 |
| Random8 | 70.14% | 851,968 | 62.5 | 75.7 | 67.2 | 77.5 | 56.8 | 86.7 | 68.3 | 66.4 |
| Adaptive8 | 69.95% | 851,968 | 60.3 | 77.6 | 67.0 | 78.3 | 56.1 | 85.1 | 67.6 | 67.6 |

源码 15d9777，配置 SHA e5e8dad（冻结），SDPA backend，单RTX4090 FP16/AMP。
same_parameter_budget=False（Full28参数约为K8方法的3.5倍）。

**数值实现说明**：旧FP16/eager首条baseline出现非有限logits，真实首个异常算子未定位。正式运行配置显式选择SDPA、保留FP16基础权重与FP16 AMP；这是复现实现选择，未运行新测试，不声称已实测修复。失败仍直接退出，不清洗NaN、不降batch、不换精度。

历史过程/失败：[训练前集成](reports/m7_pretraining_20261116.md)、[TLS部署失败](reports/m7_pretraining_deploy_failure_20261116.md)、[离线部署与CUDA首基线失败](reports/m7_cuda_calibration_failure_20261116.md)。历史中“下一步需补测/诊断/pilot”等提议已被当前用户指令替代，不再构成启动前提；历史事实本身不删除或改写为成功。

### batch256独立对照（2026-11-22完成，结果见运行记录）

验收任务：仅将单卡累积8改为32及必要关联身份/步数，保留首轮数据、真实N250/Top8、Random8层集合、3epochs、学习率、none/drop和评分语义。

- [x] 新增独立[协议配置](configs/qwen2_5_1_5b_commonsense_r16_batch256.json)与[运行profile](configs/m7_batch256_autodl.json)，不改首轮配置字节。
- [x] 两个profile分别约束累积8/32，统一推导训练计划；新对照每epoch39步、总117步、39步checkpoint，使用/丢弃样本仍9,984/16。
- [x] 新增只读来源绑定及CPU prepare/reuse-calibration；原字节复制四个输入/参考，复用真实校准与首轮实际层集合，新校准前向0。
- [x] 训练/恢复/评估使用新身份，不从旧468步续训；保护旧实验、原始数据和模型快照路径。
- [x] 新增[batch256启动器](scripts/m7_batch256.sh)，默认只说明；正式start串联fresh三方法训练、评估与新旧差值汇总，不重新校准。
- [x] 同步README、M7协议与阅读说明；不新增或运行测试，不把N1/pilot/独立诊断作为前提。
- [x] 按2026-11-22用户要求增加本地离线打包工具及服务器一次性部署/正式运行入口；只写源码，不连接服务器、不运行测试，不改训练/评估算法。
- [x] 完成本地固定提交并实际生成离线包：源码 `f3fc5d2297ecb17335d158a09078a42f10205158`，bundle 714,858 bytes；四项SHA256及Git bundle完整性检查通过。首次打包失败与修复见[本地交付记录](reports/m7_batch256_local_delivery_20261122.md)，实验测试仍NOT RUN。
- [x] 用户自行拷贝后，完成新机模型完整SHA256、四项prepared输入哈希、配置/audit pins、来源校准与三方法完成记录及环境版本的只读核对；新GPU型号差异保留，不称整盘/算法验证。
- [x] 用户手动上传完整离线交付包，助手核对文件身份并在新目录精确部署完整SHA，repo clean。此前三次工具拒绝仍保留，不算自动传输成功；未公开push。
- [x] 正式CPU prepare/reuse-calibration成功，绑定首轮19项来源，保存新prepared及复用selection、prepared.ok；训练10000、校准250、评估7500，本次前向0。
- [x] 用户明确启动后，三方法各117步训练与各7,500条评估均完成，退出码0；Full28 69.1125%、Random8 65.55%、Adaptive8 65.75%。
- [x] 保存batch64/256比较及局限：三方法均下降3.9–4.6 pp，降幅集中在hellaswag/winogrande；单seed、固定epochs下batch与更新次数联合变化，且两次硬件不同，不作因果判断。

**实际运行**：源码 `f3fc5d2`，2026-11-22T06:02:05Z 启动、08:23:57Z 结束，退出码0，错误信号0；GPU为 `NVIDIA vGPU-48GB`（可见24,564 MiB，驱动580.76.05），环境Python3.12.3/torch2.6.0+cu124/Transformers5.22.2/PEFT0.21.2。三方法均从fresh基础模型、adapter与optimizer开始，各117步、39步保存checkpoint。

**训练开销与参数量**：

| 方法 | 宏平均 | 可训元素 | optimizer步数 | 训练session秒数 | peak allocated | peak reserved | batch64宏平均 | 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full28 | **69.1125%** | 2,981,888 | 117 | 783.87 | 18.12 GiB | 22.37 GiB | 73.03% | −3.9125 pp |
| Random8 | 65.55% | 851,968 | 117 | 697.92 | 17.43 GiB | 22.83 GiB | 70.14% | −4.5875 pp |
| Adaptive8 | 65.75% | 851,968 | 117 | 697.99 | 17.43 GiB | 22.83 GiB | 69.95% | −4.20 pp |

**batch256逐任务accuracy**：

| 方法 | boolq | piqa | siqa | hella | wino | ARC-E | ARC-C | obqa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full28 | 0.657 | 0.768 | 0.662 | 0.729 | 0.528 | 0.859 | 0.664 | 0.662 |
| Random8 | 0.623 | 0.754 | 0.636 | 0.630 | 0.527 | 0.834 | 0.636 | 0.604 |
| Adaptive8 | 0.633 | 0.749 | 0.640 | 0.634 | 0.512 | 0.833 | 0.627 | 0.632 |

**逐任务差值（百分点，batch256 − batch64）**：

| 方法 | boolq | piqa | siqa | hella | wino | ARC-E | ARC-C | obqa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full28 | +2.90 | −1.70 | −3.20 | −8.80 | −9.40 | −0.60 | −4.10 | −6.40 |
| Random8 | −0.20 | −0.30 | −3.60 | −14.50 | −4.10 | −3.30 | −4.70 | −6.00 |
| Adaptive8 | +3.00 | −2.70 | −3.00 | −14.90 | −4.90 | −1.80 | −4.90 | −4.40 |

**方法间差距**（由两组宏平均计算）：Adaptive−Full 由 −3.08 pp 变为 −3.3625 pp（变化 −0.2825 pp）；Adaptive−Random 由 −0.19 pp 变为 +0.20 pp（变化 +0.39 pp）。

**解读边界**：三种方法在batch256下一致下降3.9–4.6 pp，降幅集中在hellaswag与winogrande，ARC-Easy与piqa接近持平，boolq在Full与Adaptive上反而上升；原因未确认。本对照在固定3 epochs下同时改变batch与更新次数（468→117），且两次运行硬件不同（RTX4090 vs vGPU-48GB），单seed，**不能作因果结论**。117步与468步的训练秒数几乎相同（783.87 vs 777.09 等）：前向/反向样本总量未变，减少的只是optimizer更新，**不能表述为训练提速**。Adaptive在两种batch下均低于Full，与论文主表排序不一致；两轮数值也未复现论文参考（Full 56.9%、Adaptive 59.1%）。

**NOT RUN**：单测、N1、pilot、独立结果复算、额外数值诊断与GPU恢复对照未运行；正式CPU prepare/reuse及正式训练/评估CLI已实际成功。2026-11-22续轮本地Bash/Git已恢复，首次 `git diff --check` 因3处Markdown行尾空格失败，清理后成功；这仅是源码格式检查，不记作算法或实验测试PASS。此前 `expor: command not found` 保留为历史阻塞。原文Section4.5有效64与AppendixC.2四卡256的口径仍待核验，117是本项目drop规则推导，不是作者实际步数记录。完整实施与命令见[M7协议第6节](M7_PROTOCOL.md#6-batch256对照已完成训练与评估)。

## M8 — 正式复现报告

- [x] 固定源码/模型/环境/数据/运行配置和实际命令。
- [x] 给出N250重要性与Top8、三方法效果/参数量/实际成本对照。
- [ ] 区分论文配置、复现决定和结果局限，不把镜像哈希或直接身份隔离扩大成来源/污染保证。

## 交付原则

- 不运行测试：明确记NOT RUN（用户要求），不制造PASS。
- 复用本地已下载资源；不自动下载、安装、公开push或泄露原始数据。
- 输出只建新目录，断点续跑显式选择源与新目标，不覆盖历史失败。
- 环境/数据/代码准备与正式GPU启动分开；batch256的部署、CPU准备、正式训练/评估与汇总均已按此顺序各自独立完成。
