# M7 正式实验运行协议

面向实验执行者。状态更新：**2026-11-22**。首轮 **batch64 正式实验已于2026-11-16完成**；**batch256对照已完成正式训练与全量评估（退出码0）：Full28 69.1125%、Random8 65.55%、Adaptive8 65.75%，均低于首轮batch64；实验测试NOT RUN**。结果、身份与局限见[运行结果记录](reports/m7_batch256_formal_run_20261122.md)，来源绑定见[部署准备完成记录](reports/m7_batch256_deployed_prepared_20261122.md)。M8完整复现报告尚未完成。

**2026-11-16用户“不再追加测试”的决定继续生效。** 不新增或补跑单测、N1门禁、pilot、独立复算、GPU恢复对照或额外数值诊断，也不把这些历史流程作为新实验启动前提。正式计算中的输入身份、有限值、冻结权重、LoRA白名单和hook异常清理保护继续保留。

[正式CLI](scripts/run_m7_experiment.py) 共用显式profile；[首轮运行配置](configs/m7_formal_autodl.json) 和 [首轮启动器](scripts/m7_formal.sh) 仍对应已完成的batch64，不是batch256入口。新对照使用 [batch256运行配置](configs/m7_batch256_autodl.json) 和 [独立启动器](scripts/m7_batch256.sh)，见第6节。旧 [run_m7_pretraining.py](scripts/run_m7_pretraining.py) 仅作历史工具，不再使用。本地实现不授权连接或启动服务器、付费GPU、完整训练或评估，不覆盖既有结果。

## 1. 首轮实验目标与参数（batch64，已完成）

论文依据为Algorithm1、Section4.3–4.5、Section5.1/Table1及AppendixC.1–C.3；下表也包含明确的复现决策，不能把所有字段都视为作者原实现。

| 项目 | 首轮实际设置 |
|---|---|
| 模型 | Qwen/Qwen2.5-1.5B（非Instruct），28层 |
| revision | `8faed761d45a263340a0528343f099c05c9a4323` |
| 校准 | 固定训练子集中的250条；冻结/eval/inference_mode；Attention、MLP模块输出分别zero-ablation |
| 选层 | 始终测同一原始预测token的概率；两项绝对差逐样本平均；全28层Top8，并列层号升序 |
| 方法 | Full28 / Random8 / Adaptive8；Random独立seed20261115 |
| LoRA | 所选层Q/K/V，rank16、alpha32、dropout0、bias none；基础权重冻结 |
| 训练 | 固定抽样10,000条、训练seed42、3 epochs；AdamW lr1e-4、wd0.01、betas(0.9,0.999)、eps1e-8，无warmup或scheduler |
| 精度 | 基础FP16、adapter master FP32、CUDA FP16 AMP |
| batch | 单卡micro8 × accumulation8 = 全局有效64 |
| 文本 | 规范Alpaca纯文本，不用Qwen chat模板；答案和EOS监督，prompt/pad labels=-100 |
| 长度 | 训练/校准右截断512，训练右pad到8倍数；评估保留完整前缀，本批最长521 |
| 顺序/余量 | none/drop；每epoch使用9,984条、丢同一批16条；156步/epoch，468步/方法 |
| checkpoint | `checkpoint_every=156`，单位是optimizer更新步；在156、312、468步的完整组边界保存 |
| 评估 | 七任务各1,000条、OBQA500条，合计八任务7,500；greedy、最多32新token；合法标签解析，八任务等权宏平均 |

模板、mask、实际抽样、并列规则、none/drop、Random对照、评估截断和解析规则属于**复现决策**，不是作者逐样本逐token实现声明。Full和K8不是同参数预算；正式记录的可训练元素分别为2,981,888与851,968，Full是K8的3.5倍。

**[待核验：论文batch口径]** Section4.5写有效batch64；AppendixC.2写每卡8、累积8，并括注四卡DDP合计256。首轮明确采用单卡64，与附录的四卡总256不同，但不能忽略正文64的表述而断言Table1一定采用256。117步是第6节按本项目样本量和drop规则推导的新目标，不是作者公开的实际更新步数。单卡累积与四卡DDP也不保证逐位等价。

本次文档依据已有论文原文文本提取核对这些段落；本机PDF页面渲染此前因缺少pdftoppm不可用，不声称重新渲染核查了原表。

### 数值实现与历史失败

**[复现决策/已完成运行设置]** 首轮显式使用原生SDPA，基础FP16/adapter FP32/AMP FP16不变。此前FP16/eager在首条未消融baseline产生非有限logits，失败见 [历史报告](reports/m7_cuda_calibration_failure_20261116.md)。后续SDPA正式校准、训练和评估已经完成，但未定位旧eager首个异常算子，也没有受控backend因果对照，不能将旧失败改写为成功或声称根因已修复。

backend单独记录在运行配置与checkpoint身份中；本次不修改 [首轮冻结配置](configs/qwen2_5_1_5b_commonsense_r16.json) 或其历史哈希链。正式运行遇到NaN/Inf或OOM立即失败，不清洗概率、不静默减少batch或替换精度、不自动重试。

Adaptive必须基于真实N250校准，不能因取消测试而伪造或省去算法依据。第6节的CPU来源复用已成功绑定首轮已完成的真实校准，不使用默认层替代校准；本次前向0，不把复用记成新N250。

## 2. 已有环境、数据与产物位置

以下是首轮已经使用的资源记录。2026-11-22用户克隆到新机并自行拷贝资源后，已通过 `connect.cqa1.seetacloud.com:48898` 只读核对：既定路径恢复、固定模型完整SHA256及四个输入字节匹配、环境元数据与首轮校准/三方法完成标记一致。新机报告 `NVIDIA vGPU-48GB`、可见24564 MiB，不能当作原RTX4090；其余核对范围与局限见[迁移后准备记录](reports/m7_migrated_resources_ready_20261122.md)。这不是整盘或算法验收；随后用户手动上传交付包，固定SHA部署和正式CPU prepare/reuse已成功，详见[完成记录](reports/m7_batch256_deployed_prepared_20261122.md)。此前工具传输拒绝保留为历史。关机不等于销毁，也不构成数据永久保存保证。

- 主机：SSH别名 `autodl`，单RTX4090 24GB。
- Python、原始数据、snapshot和work的绝对路径以 [首轮运行配置](configs/m7_formal_autodl.json) 为准。
- 已有依赖：Python3.12.3、torch2.6.0+cu124、Transformers5.22.2、PEFT0.21.2。
- 数据根：/root/autodl-tmp/adaptive-lora-m7-data-20261115-04；九个JSON在其data子目录，固定抽样来源为audit/audit.json。
- 数据revision：`816657208af4db747803f87ba40a4c71383fed7a`；训练总体170,420行，固定抽10,000，校准为其内250条。
- 模型：固定1.5B snapshot；3,087,467,144 bytes safetensors已经下载并核对LFS哈希。
- 首轮部署与结果根如下，原始数据和旧失败目录保持独立：

```text
/root/autodl-tmp/adaptive-lora-m7-pretraining-20261116-01/formal-ready-01/
  repo/   # 正式计算源码15d977797e9b2b0024453df67141ffd23d694fbb
  work/   # 已完成首轮数据、校准、训练、评估和汇总
```

来源仍保留镜像未独立官方认证、固定LICENSE原文未取得，以及语义/预训练污染未排除的局限。模型、数据、实际prompt/token和作者原运行是否逐项相同，尚未证明；哈希只能检查约定对象的一致性，不能认证全部来源或排除污染。

后续计划复用既有资源，不自动重新下载、安装或升级。原始数据、私有ID/生成明细、权重及checkpoint不公开上传；GitHub代码与结果文字不是这些私有产物的完整备份。

## 3. 首轮入口用法（历史参考，不要求重跑）

现有首轮profile指向已完成的work，输出已存在。**不能直接再次运行prepare/start覆盖旧结果，也不能把旧start当成batch256命令。** 新对照的独立入口见第6节，不能混用首轮profile。

```bash
# 无参数只显示原有命令，不启动GPU。
bash scripts/m7_formal.sh

# 以下只保留已完成首轮的流程用法；本次不执行：
# bash scripts/m7_formal.sh prepare
# bash scripts/m7_formal.sh start
```

首轮start的调用顺序为：prepare在此前单独完成；start先calibrate，再依次执行full、random_k、adaptive_k的train和evaluate，最后summarize。shell某阶段失败即退出，不自动重试或跳过已有阶段。

逐阶段CLI用法如下，仅作首轮接口说明：

```bash
# 既有解释器与首轮profile，不切换环境或自动安装。
PY=/root/autodl-tmp/adaptive-lora-m7-20261115-02/venv/bin/python
ENTRY=scripts/run_m7_experiment.py
PROFILE=configs/m7_formal_autodl.json

# 已完成阶段的调用形式；旧输出存在，本次不执行：
# "$PY" -I "$ENTRY" calibrate --execute --profile "$PROFILE"
# "$PY" -I "$ENTRY" train --execute --method full --profile "$PROFILE"
# "$PY" -I "$ENTRY" evaluate --execute --method full --profile "$PROFILE"
# 另两方法使用random_k、adaptive_k；最终汇总形式为：
# "$PY" -I "$ENTRY" summarize --profile "$PROFILE"
```

`--execute`是误启动保护，不是费用审批系统或测试开关。首轮正式入口没有沿用旧pilot的1800秒截止；这不表示可以借用旧授权自动启动新对照或延长失败作业。无需运行协议预检器、pytest/unittest、N1或pilot。

## 4. 数据、结果和续跑边界

首轮运行配置work_dir下已经生成以下阶段产物；目录树是阅读索引，不表示本次重新查询或已完整复制到本地：

```text
prepared/        manifest.json、训练/校准/评估输入与独立参考答案（private）
calibration/     原始概率轨迹、250条校准结果、selection.json、summary.json
train-full/      3epochs日志、完整组checkpoint、参数/显存统计、result.json
train-random_k/
train-adaptive_k/
eval-full/       私有生成/逐样本评分、公开metrics.json
eval-random_k/
eval-adaptive_k/
comparison/      summary.json、comparison.csv
```

阶段结果记录配置、文件指纹、来源SHA和实际环境。每阶段仅创建新目录；已有失败或成功结果不删除、不覆盖。评估只把前缀传入模型，全部预测生成后才读取独立参考评分；predictions文件非空或目录存在不是阶段完成证明。

首轮每156次optimizer更新及最终安全边界保存一次checkpoint，包含adapter/AdamW/GradScaler/默认RNG和游标，不保存基础权重；本次不是GPU续跑对照测试。保存点必须在完整累积组、scaler.update和清梯度之后，完整训练的游标为epoch4、next_micro_batch0、global_step468。

同一实验若需要中断续跑，仍须显式选择源checkpoint和新目标目录，不能原地续写；旧接口形式仅供参考：

```bash
# 首轮同身份恢复示意，不是batch256启动方式，本次不执行：
# "$PY" -I "$ENTRY" train --execute --method full --profile "$PROFILE" \
#   --resume /绝对路径/checkpoint-step-000156 --output /新的绝对路径/train-full-resumed
# 对该结果评估时使用--training-dir指定新的训练输出。
```

新目录的session时间只代表本次会话，不冒充累计训练成本。标准自动汇总只读取profile标准方法目录；自定义恢复输出不能自动纳入，须明确支持其汇总来源。不同accumulation或配置身份是新实验，不能从旧468步checkpoint续训来代替从头训练。

## 5. 首轮完成记录与当前操作边界

以下为2026-11-16已有正式结果，非本次重新运行或独立复算：

| 阶段 | 已记录的完成状态 |
|---|---|
| 环境与资源 | 独立Linux环境、固定1.5B模型、九个JSON均已准备并用于正式运行 |
| 数据装配 | DATA_PREPARED_NO_MODEL_EXECUTED；训练10,000、校准250、评估7,500及独立参考已保存 |
| 校准 | FORMAL_CALIBRATION_COMPLETE；N250、28层、真实Top8，合计14,500次前向（含恢复前向） |
| 训练 | 三方法均FORMAL_TRAINING_COMPLETE；各3 epochs、468步；最终checkpoint已生成 |
| 评估 | 三方法均FORMAL_EVALUATION_COMPLETE；各7,500条，八任务宏平均 |
| 汇总 | FORMAL_COMPARISON_COMPLETE；JSON/CSV已生成 |

| 方法 | 宏平均accuracy | 可训练元素 | optimizer步数 | 训练session秒数（约） |
|---|---:|---:|---:|---:|
| Full28 | **73.03%** | 2,981,888 | 468 | 777.09 |
| Random8 | 70.14% | 851,968 | 468 | 691.86 |
| Adaptive8 | 69.95% | 851,968 | 468 | 691.51 |

逐任务结果见 [REPRO_PLAN正式结果节](REPRO_PLAN.md#正式实验结果2026-11-16-完成)。原始Top8及各方法层集合以远端selection/identity为准；迁移后仅只读核对选择数量及相关绑定，未在报告中导出这些数组，不填写猜测层号。

训练session计时不是整个train命令墙钟：不含模型加载、LoRA初始化和多数前置处理，但包含循环、checkpoint写入及最后审计等。当前评估metrics没有专用elapsed字段，不能补造精确评估秒数；显存allocated/reserved统计也不能与nvidia-smi占用混为一谈。

首轮观测为Full > Random > Adaptive，没有重现论文中Adaptive相对Full的优势。单seed、单Random层集合不构成统计显著性结论；论文Full/K8本来就不是同参数预算。不能从数值有限和流程完成推导作者输入完全一致或实现无缺陷。

**测试状态保持NOT RUN（用户要求）**：正式入口新增后未补跑单测、N1、pilot、独立评分复算或1.5B CUDA中断续训对照；历史CPU测试和旧CUDA失败仍按原范围解释。首轮训练、保存checkpoint并在评估中恢复，不等于已经做过连续/中断续训对照。

当前已完成batch256固定源码部署、正式CPU prepare/reuse、三方法各117步训练、各7,500条评估及comparison汇总，退出码0；未运行实验测试。此前工具上传拒绝仍保留为历史，用户手动上传后部署命令已成功。完整M8报告、作者精确数据/模板/模型版本与batch口径等问题仍未完成。

## 6. batch256对照（已完成训练与评估）

### 6.1 问题、依据与解释边界

**[复现决策/方案记录，2026-11-22]** 将单卡gradient_accumulation从8提高到32，使全局有效batch从64变为256；在相同3 epochs与学习率下，对照三方法的效果及相对排序。

依据是论文AppendixC.2的四卡全局256口径及首轮更新次数差异，但须同时保留Section4.5的64表述。不能称117为已确认的作者步数，也不预先断言原结果差异由batch导致。

这个设计改变了batch大小和optimizer更新频率：它研究二者在固定epochs下的联合影响，不能分别隔离“纯batch效应”和“纯步数效应”。单卡累积32在相同样本分组、loss归一化等前提下对齐有效样本规模，不声称逐位重放四卡DDP。

### 6.2 参数与样本使用计划

| 项目 | 首轮batch64（已完成） | 新batch256（计划） |
|---|---:|---:|
| micro-batch / world_size | 8 / 1 | 8 / 1 |
| gradient_accumulation | 8 | **32** |
| 全局有效batch | 64 | **256** |
| epochs / 学习率 | 3 / 1e-4 | 3 / 1e-4 |
| training_order / final_partial_group | none / drop | none / drop |
| 每epoch micro-batch总数 | 1,250 | 1,250 |
| 每epoch使用micro-batch | 1,248 | 1,248 |
| 每epoch optimizer更新 | 156 | **39** |
| 三epoch optimizer总更新 | 468 | **117** |
| 每epoch使用 / 丢弃样本 | 9,984 / 16 | 9,984 / 16 |
| 三epoch样本访问量 | 29,952 | 29,952 |
| checkpoint_every（optimizer步） | 156 | **39** |
| 预期checkpoint步号 | 156、312、468 | **39、78、117** |

新计划算术：`1,250 = 39 × 32 + 2`个micro-batch，`10,000 = 39 × 256 + 16`条样本，`3 × 39 = 117`次更新。none顺序下，两种batch均丢相同后缀16个不同样本，三epoch合计48个样本-次；不是48个不同样本。新完整游标应为epoch4、next_micro_batch0、global_step117。

除batch及其必要关联项外，计划固定以下条件：

- Full28、Random8、Adaptive8都重训，各方法从同身份基础模型、fresh adapters、fresh optimizer/scaler开始；不继承旧训练权重或动量。
- 固定原10,000条训练行、实际监督token/mask/labels、顺序、训练seed42、3 epochs和原优化器参数；不同时调学习率或添加scheduler。
- 固定模型revision、Q/K/V、rank16/alpha32、dropout0、bias none、基础FP16/adapter FP32/FP16 AMP、SDPA；不换backend、依赖或量化策略。
- 固定原Random8实际层集合，不能只凭另一个默认seed重抽；Adaptive固定首轮真实N250的Top8，不因batch重新选层。
- 固定同一7,500条评估输入/参考、完整前缀、greedy最多32新token、合法标签解析及八任务等权宏平均；不调整评分规则以追近论文分数。

### 6.3 本地实现与旧产物复用

**以下执行支持中，固定源码部署及CPU准备/复用已实际完成，GPU训练、评估和汇总未运行。** 首轮冻结JSON、运行profile和产物不修改；所有新产物在独立部署根内，证据见[完成记录](reports/m7_batch256_deployed_prepared_20261122.md)。

1. **独立配置与profile**：[协议配置](configs/qwen2_5_1_5b_commonsense_r16_batch256.json) 使用 `m7-commonsense-r16-single-gpu-batch256-v1`，累积32；[运行profile](configs/m7_batch256_autodl.json) 设置checkpoint_every39，新work为 `/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01/work`。该远端work已保存prepared与复用calibration；repo固定为 `f3fc5d2297ecb17335d158a09078a42f10205158` 且clean，见第6.7节。
2. **精确协议与动态计划**：[m7_protocol.py](src/adaptive_lora/m7_protocol.py) 将两个profile分别绑定累积8/32，其余固定值继续检查，不接受任意batch。`training_plan` 统一推导完整组数、使用/丢弃样本和最终游标；[执行层](src/adaptive_lora/m7_experiment.py) 的prepare、train、evaluate、summarize共享计划，不再用468作为所有实验的终点。训练引擎的loss、AMP、组内平均、none/drop和checkpoint数学不修改。
3. **只读来源与原字节输入**：[m7_reuse.py](src/adaptive_lora/m7_reuse.py) 要求首轮prepared、真实校准、三方法训练identity/result、metrics和comparison完整一致。新prepared逐字节复制四个输入/参考文件，不重新分词或抽样；新manifest绑定新身份并保存 `source_reuse`。后续阶段再次核对来源快照，训练时核对实际监督张量与顺序hash。
4. **真实校准复用**：`reuse-calibration` 只复制原概率轨迹、校准结果和旧selection原字节（另存 `source-selection.json`），建立绑定新prepared的selection。旧文件哈希保留，不拿新身份伪装旧文件；完成标记为 `FORMAL_CALIBRATION_REUSED`，本次前向数0，来源前向数14,500。Random8和Adaptive8采用首轮训练identity中的实际层集合，并与旧seed/真实Top8核对，不为新实验重新抽层。新profile拒绝 `calibrate`，不能无意重跑GPU校准。
5. **恢复及输出保护**：训练/评估使用新profile、协议、累积数、实现和来源身份，拒绝旧batch64 checkpoint。每39步及最终安全边界保存，最终游标117；自定义输出也不能与旧实验根、原始数据根或模型snapshot重叠。所有阶段仅建新目录，失败保留，不删除、不覆盖、不自动重试。
6. **来源局限**：JSON和文件指纹工具见 [m7_run_io.py](src/adaptive_lora/m7_run_io.py)。它们核对可信本地存储中的内容/字节一致性，不构成来源认证或独立重评分；旧轨迹仅绑定并复制，不重算重要性。首次实际准备时若旧来源缺失、哈希/环境/层集合不一致，立即停止；不重新校准、重新抽样或补造旧产物。当前环境与旧来源环境记录也须相同，不自动安装或切换依赖。

来源pins写在新profile的 `reuse_source` 中：

| 来源身份 | 固定值 |
|---|---|
| 首轮源码 | `15d977797e9b2b0024453df67141ffd23d694fbb` |
| 首轮配置文件SHA256 | `e5e8dad366dc26198d41c9a0ffad3715a30a0c020a4146b02d3e77cb17e3c87f` |
| 首轮运行profile文件SHA256 | `19dd4359f688b8d6de7db4a59cf90de2a3b022ac7feb7604d69b1c926a4e211d` |
| 首轮implementation SHA256 | `9db2dab998184ee704c6a924d8f3b324fe23c73a3bc618e17ffa3e3aec6568b6` |

这些值来自首轮记录；本轮正式prepare/reuse已执行新m7_reuse的来源一致性检查并绑定19项文件，完整来源快照保存在新manifest，实际层集合从来源绑定进入新selection。本轮未独立重算校准或评分，也未做全部旧checkpoint备份；训练时仍须核对实际监督张量和基础权重。来源读取保护不是新增单测、N1、pilot或独立数值诊断。

### 6.4 新入口与分阶段命令（CPU与正式流程均已完成）

在已部署repo根目录使用以下接口，沿用既有解释器，不下载或安装。CPU prepare已完成，不应重复调用：

```bash
bash scripts/m7_batch256.sh          # 默认只显示用法，不启动GPU。
# 接口示例：CPU prepare已由部署入口完成，不重复执行；GPU start尚未执行。
# bash scripts/m7_batch256.sh prepare  # CPU prepare + reuse-calibration，零模型前向。
# bash scripts/m7_batch256.sh start    # 另获GPU授权后：三方法新训练/评估 + 汇总。
```

新start不再calibrate，也不自动prepare。必须已有新prepared和复用selection；随后依次full、random_k、adaptive_k各训练117步、评估7,500条，最后summarize。任一步失败即停；已有目录不会跳过，也不会用旧 `m7_formal.sh start` 替代。

下列是分阶段CLI用法；CPU prepare/reuse已由部署入口实际调用，不重复执行。GPU命令仅作示例，不构成启动授权：

```bash
PY=/root/autodl-tmp/adaptive-lora-m7-20261115-02/venv/bin/python
ENTRY=scripts/run_m7_experiment.py
PROFILE=configs/m7_batch256_autodl.json

# CPU阶段；reuse-calibration不是calibrate，不需要--execute。
# "$PY" -I "$ENTRY" prepare --profile "$PROFILE" --require-batch256
# "$PY" -I "$ENTRY" reuse-calibration --profile "$PROFILE" --require-batch256
# GPU阶段；另两方法使用random_k、adaptive_k。
# "$PY" -I "$ENTRY" train --execute --method full --profile "$PROFILE" --require-batch256
# "$PY" -I "$ENTRY" evaluate --execute --method full --profile "$PROFILE" --require-batch256
# "$PY" -I "$ENTRY" summarize --profile "$PROFILE" --require-batch256
```

wrapper使用 `--require-batch256` 防止误传首轮profile；CLI在GPU初始化前拒绝不匹配的profile/校准phase。`M7_PYTHON`、`M7_PROFILE` 可显式指定既有解释器与profile，但不取消内部来源及环境约束。

同一batch256身份的中断恢复仍须指定 `--resume` 和新的 `--output`，评估再用 `--training-dir`；来源必须是该新实验的未完成checkpoint，不能是旧468步实验。已完成checkpoint不需要再train，应通过其完整训练result直接evaluate；零新增步没有新checkpoint时拒绝写正式训练result。标准summarize仅读取profile标准方法目录，**自定义恢复输出尚不支持自动纳入汇总**，不能假装脚本已支持任意恢复路径。阶段分开执行可显式选路径，不自动重试或清理部分产物。

### 6.5 输出与比较口径

新work沿用第4节结构，但calibration增加 `source-selection.json`，prepared manifest保存完整来源快照。完成三方法后，comparison目录计划生成：

- `summary.json`、`comparison.csv`：新三方法宏平均、逐任务accuracy、可训练参数、有效batch、累积数、使用/丢弃样本、optimizer步数、最后session时间及峰值显存字节。
- `batch_comparison.json`、`batch_comparison.csv`：每方法batch64/256宏平均、逐任务差值（百分点）、参数量、更新数与最后session秒数；JSON另含两套训练计划和来源comparison哈希。
- `batch_comparison.json` 的 `method_gaps`：两组内Adaptive−Full、Adaptive−Random及其变化（百分点）。summary最后写出，只有完成标记与完整记录一致才作为完成结果。

这些输出当前均未生成。117步训练日志、39/78/117 checkpoint、私有生成/评分和实际环境将由未来运行保存。原始数据与私有结果留在授权存储，不自动复制到本地或公开发布，不能把文字记录当作完整备份。最后session耗时不是恢复前后累计成本；新旧评估都未新增专用elapsed字段，不补造精确值。

一轮结果即使更接近论文，也不能直接证明唯一原因就是batch；若仍不接近，也不能推导batch没有任何作用。保留单seed、作者数据/模板/评分未逐项一致和DDP非逐位等价等局限，不因结果不符预期自动追加seed或新实验。

micro-batch仍为8，前向/反向总样本量不变，optimizer步数减少不代表训练总耗时缩至1/4，评估量也不变；峰值显存同样不能无实测就给出保证或性能结论。

### 6.6 当前进度与授权

- [x] 更新首轮完成状态并登记batch256方案。
- [x] 本地实现独立配置/profile、117步执行、39步checkpoint、来源复用及差值汇总支持。
- [x] 本地源码固定提交并完成离线交付及文件完整性检查，见第6.7节；这不是实验测试。
- [x] 用户手动上传后在新目录部署固定SHA，repo clean；旧资源与结果保留。
- [x] 新机正式CPU prepare/reuse-calibration成功，绑定19项来源，本次模型前向0，prepared.ok已保存。
- [x] 用户明确启动后，三方法各117步训练与各7,500条评估完成，退出码0；comparison四份产物已生成。
- [x] 保存新汇总及batch64/batch256对照，按实际结果记录，不预设改善。

**当前已完成batch256固定源码部署、CPU prepare/reuse、三方法训练、全量评估与汇总，退出码0。实验测试NOT RUN（用户要求），未push。** 此前工具三次拒绝完整Git历史上传后，用户手动上传文件，助手未绕过限制。prepare绑定19项来源、原字节复制四个输入、复用真实校准及实际层集合（前向0）；训练与评估结果、局限见[运行结果记录](reports/m7_batch256_formal_run_20261122.md)。不把本次结果当作论文效果复现或因果结论；是否追加seed或诊断由用户另行决定。

### 6.7 本地先交付，服务器只执行必要流程（2026-11-22）

用户要求先完成本地工作，再自行启动服务器，以缩短付费开机时间。**本地源码与离线交付已于2026-11-22完成**：Bash/Git恢复执行后，清理首次格式检查发现的3处Markdown行尾空格；首次打包又因Git无路径根tree的路径索引失败，在打包器补充边界处理并提交后成功。此前 `expor: command not found` 不再复现，但旧包装层错误根因未确认，也未修改shell配置。详见[本地交付记录](reports/m7_batch256_local_delivery_20261122.md)，不将历史失败改写为首次成功，不为本地交付启动GPU服务器。

两项交付支持均已用于实际本地打包/远端CPU准备，GPU入口尚未运行：

- [build_m7_batch256_bundle.py](scripts/build_m7_batch256_bundle.py)：只用本地标准库与Git，从干净HEAD制作完整离线bundle，输出完整commit、必要源码文件hash、交付文件hash和SHA256SUMS；不commit/push、不联网、不安装、不运行测试或模型。拒绝dirty来源、旧配置pin变化、明显私有资源历史路径和超过64MiB的包。路径筛查不是完整秘密扫描，调用者仍须审查可信源码及历史，不能把私有数据或凭据打包。
- [deploy_m7_batch256.sh](scripts/deploy_m7_batch256.sh)：随离线包复制的服务器入口，默认只说明。只核对交付文件完整性、在新目录导入本地Git对象并检出固定SHA，沿用原解释器/数据/权重；不访问GitHub、不pull、不pip install、不补环境验收。`prepare`只CPU准备；`run --execute`串联新部署、输入/校准复用及全部正式训练/评估/汇总；已有prepare后可用 `start --execute`，不重复部署或准备。

实际本地命令（在固定源码的干净工作树执行，现有输出不应再次覆盖）：

```bash
.venv/Scripts/python.exe -I -X utf8 scripts/build_m7_batch256_bundle.py \
  --output .cache/m7-batch256-release-20261122-01
```

**实际交付目录** [.cache/m7-batch256-release-20261122-01/](.cache/m7-batch256-release-20261122-01/) 包含 `source.bundle`、`source_commit.txt`、`deploy_m7_batch256.sh`、`release.json`、`SHA256SUMS`。打包返回 `LOCAL_OFFLINE_BUNDLE_COMPLETE`；四项SHA256均OK，`git bundle verify` 确认完整历史、无外部前置提交。身份如下：

| 项目 | 实际值 |
|---|---|
| 包内源码完整SHA | `f3fc5d2297ecb17335d158a09078a42f10205158` |
| bundle大小 | 714,858 bytes |
| bundle SHA256 | `60d7445101c9a3df90d2e8868770a2ef2b6b34e2e381b238eff874b90f8ac075` |
| SHA256SUMS文件SHA256 | `0c279daad3ff78bc51d54295518042a8ce6b914c44a224255764799d378e44e4` |

后续文档记录提交不改变包内源码SHA，远端应使用 `source_commit.txt`，不能换用浮动HEAD。交付状态不是实验测试通过或GPU授权；失败仍须保留并如实记录，不把部分包上传或部署。

服务器已使用用户手动上传的完整交付目录完成部署与CPU准备；下面是**尚未执行的GPU启动形式**，不构成本轮GPU授权。部署目录已存在，不能再使用run或prepare：

```bash
# 仅在用户明确授权正式GPU计算后执行；launch日志必须是新路径。
# nohup保证SSH断开后进程可继续；脚本本身不自动后台化或调度任务。
# nohup bash /root/autodl-tmp/m7-batch256-upload-20261122-01/deploy_m7_batch256.sh start --execute \
#   > /root/autodl-tmp/m7-batch256-upload-20261122-01/launch-01.log 2>&1 < /dev/null &
```

必要流程仅为：**小包传输/完整性核对 → 固定源码落新目录 → 原输入原字节复制与真实校准引用 → 三方法各117步训练/7,500条评估 → 新旧汇总**。不重新下载数据或模型、不重新分词抽样、不新跑N250、不执行单测/N1/pilot/独立诊断或额外恢复对照。不为省时间削减正式评估量，也不修改prompt、loss、backend或生成算法。

运行日志在新部署根的 `logs/orchestration.log`、`logs/events.tsv`；CPU准备成功另写 `prepared.ok`，GPU请求另写 `start.requested`，防止重复启动。只有正式入口成功完成才记录该阶段COMPLETE；失败即停，保留退出码和现有产物，不自动重试、清理或关机。若需要续跑，显式选同身份断点和新输出，不重复启动整个流程。

必须等服务器可用后才能核对旧产物是否仍存在、环境是否与来源记录一致；这是正式输入读取的必要保护，不是新增测试。总体耗时以实际训练/全量评估为主，不能根据更新步数少四倍就承诺总开机时间缩至四分之一。最终是否关闭服务器仍由用户决定，不自动关机。

本地交付、用户上传、固定SHA部署、CPU prepare/reuse、三方法训练、全量评估与comparison汇总均已完成，退出码0。**当前无新作业运行，GPU占用已释放。** 三方法在batch256下均低于batch64，原因未确认；单seed、固定epochs下batch与更新次数联合变化，且两次硬件不同，因果解释不成立。不自动追加seed、诊断或新实验，不补测试，不重新校准。
