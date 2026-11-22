# Adaptive-LoRA 项目代码研读手册

> 阅读对象：希望从头理解本项目、能沿源码追踪一次完整实验的项目维护者。
>
> 编写日期：2026-11-16；batch256导航更新：2026-11-22。正文的468步、156步保存与数据示例主要解释已完成的batch64首轮（源码 `15d977797e9b2b0024453df67141ffd23d694fbb`）；新增batch256路线见第4.4节，现已固定SHA部署、完成CPU准备与正式训练/评估；结果与局限见[运行记录](../reports/m7_batch256_formal_run_20261122.md)。以当前仓库函数实现为准，历史行号可能因扩展移动，请按链接中的函数名定位。本手册是阅读导航，不是新的实验验收报告。
>
> 本轮只阅读源码、配置及已有记录，未运行测试、模型或远端作业。论文 PDF 页面渲染因本机缺少 `pdftoppm` 不可用；论文说明对照仓库已有的原文文本提取节选（Algorithm 1、Section 4.3–5.4、Appendix C.1–C.3），不声称本轮重新渲染核查了原 PDF 表格。论文原文、项目规格、实验记录与本手册若有差异，应分别核实，不以手册覆盖原始证据。

## 目录

1. [先建立项目全貌](#1-先建立项目全貌)
2. [推荐阅读顺序](#2-推荐阅读顺序)
3. [目录和模块地图](#3-目录和模块地图)
4. [正式入口与配置](#4-正式入口与配置)
5. [一条数据如何变成模型输入](#5-一条数据如何变成模型输入)
6. [模型结构与校准选层](#6-模型结构与校准选层)
7. [选择性 LoRA 注入](#7-选择性-lora-注入)
8. [训练循环与梯度累积](#8-训练循环与梯度累积)
9. [checkpoint 与断点恢复](#9-checkpoint-与断点恢复)
10. [生成、答案解析与评分](#10-生成答案解析与评分)
11. [产物、日志和耗时如何阅读](#11-产物日志和耗时如何阅读)
12. [如何正确理解本次结果](#12-如何正确理解本次结果)
13. [历史流程、测试与可追溯性](#13-历史流程测试与可追溯性)
14. [研读练习与修改导航](#14-研读练习与修改导航)

## 1. 先建立项目全貌

### 1.1 项目要回答什么问题

普通 Full LoRA 在全部 Transformer 层的目标投影上增加低秩参数；Adaptive-LoRA 先用冻结基础模型估计层重要性，再只在选中层注入 LoRA。

把整个项目压缩成一句话：

**固定数据 → 冻结基础模型做独立 zero-ablation → 汇总层重要性 → Top-K → 仅所选层 Q/K/V LoRA 训练 → 从 checkpoint 恢复后统一评估。**

这里有三个不同概念：

- **校准（calibration）**：不训练，不用答案标签计算重要性，只看模型自己的原始预测 token 的概率变化。
- **训练（training）**：有答案监督，用反向传播更新 LoRA 的 A/B；基础权重冻结。
- **评估（evaluation）**：不更新权重，先生成续文，再用独立参考答案评分。

论文标题中的 path patching 是机制分析背景；当前选层实现是 **frozen-base zero-ablation**，不能把两个操作视为同一种算法。

### 1.2 两条实现路线，不要串读成一条

| 路线 | 用途 | 模型与数据 | 主要入口 |
|---|---|---|---|
| M0–M6 工程 smoke | 逐步验证结构、hook、固定 token、选层、短训练和评分接口 | 0.5B/24 层；N30/Top7；CPU；极短合成训练/评估 | [run_calibration.py](../scripts/run_calibration.py)、[train.py](../scripts/train.py)、[compare_baselines.py](../scripts/compare_baselines.py) |
| M7 正式流程 | 当前首轮常识任务实验 | 1.5B/28 层；N250/Top8；固定常识训练子集；单 CUDA | [m7_formal.sh](../scripts/m7_formal.sh)、[run_m7_experiment.py](../scripts/run_m7_experiment.py) |

M7 **复用**模型结构发现、消融、校准、选层、LoRA 注入和 causal loss；**另建**正式数据、batch、AMP、会话、完整 checkpoint 与任务评分流程。文件名不带 `m7_` 不等于已经废弃；例如 [calibration.py](../src/adaptive_lora/calibration.py) 仍是正式算法核心。

### 1.3 阅读资料的职责

| 资料 | 回答的问题 | 不应当被用来证明什么 |
|---|---|---|
| [本地论文 PDF](../papers/adaptive_lora.pdf) | 作者定义的算法、设置和结果是什么？ | 不自动提供未公开的逐 token 实现 |
| [PAPER_SPEC.md](../PAPER_SPEC.md) | 论文事实、复现决策、待核验项如何区分？ | 不能替代论文原文 |
| [REPRO_PLAN.md](../REPRO_PLAN.md) | 做到哪一步，已记录哪些结果？ | 勾选不是独立验证或完整 M8 报告 |
| [M7_PROTOCOL.md](../M7_PROTOCOL.md) | 正式流程怎样组织、产物怎样保存？ | 准备阶段的措辞不代表最新服务器状态 |
| [configs/](../configs/) | 机器实际读取哪些设置？ | 配置存在不代表已经执行 |
| [reports/](../reports/) | 某次运行有哪些历史证据和局限？ | 旧报告中的状态不能当作当前快照 |
| 本手册 | 应按什么顺序读代码、哪些约束最重要？ | 不证明源码无缺陷或论文效果已复现 |

**状态阅读提醒**：仓库保留了大量阶段性文字，README、协议以及配置注记中仍可能出现“准备中”“未测试”等当时的状态。当前 [REPRO_PLAN.md 的结果节](../REPRO_PLAN.md#正式实验结果2026-11-16-完成) 已记录正式运行结束；判断某次运行还要看其源码 SHA、时间与产物，而不是只搜到一段状态描述。

## 2. 推荐阅读顺序

不要第一遍就逐行读所有审计、序列化和历史部署脚本。建议分三轮。

### 第一轮：建立一条完整主线

| 顺序 | 阅读位置 | 读完应能回答 |
|---|---|---|
| 1 | [论文规格](../PAPER_SPEC.md) §2、§4、§5 + [当前计划](../REPRO_PLAN.md) | 算法目标是什么？当前实验与论文有哪些差异？ |
| 2 | [启动器](../scripts/m7_formal.sh) + [正式 CLI](../scripts/run_m7_experiment.py) | start 会依次启动什么？哪些参数才会真正使用 GPU？ |
| 3 | [m7_experiment.py](../src/adaptive_lora/m7_experiment.py) 的五个阶段函数 | 每个阶段读什么、调用谁、写什么？ |
| 4 | [正式配置](../configs/qwen2_5_1_5b_commonsense_r16.json) + [运行 profile](../configs/m7_formal_autodl.json) | 算法设置与机器路径为什么分开？ |

### 第二轮：展开核心计算

按“数据 → 校准 → 训练 → 评估”读：

1. [m7_protocol.py](../src/adaptive_lora/m7_protocol.py) 的模板与任务标签。
2. [m7_dataset.py](../src/adaptive_lora/m7_dataset.py) 的来源身份、抽样与审计。
3. [m7_tokenization.py](../src/adaptive_lora/m7_tokenization.py) 的监督边界、截断和 padding。
4. [model_loader.py](../src/adaptive_lora/model_loader.py) → [ablation.py](../src/adaptive_lora/ablation.py) → [calibration.py](../src/adaptive_lora/calibration.py) → [selection.py](../src/adaptive_lora/selection.py)。
5. [trainer.py](../src/adaptive_lora/trainer.py) 的 `attach_selective_lora`、`audit_lora`、`causal_loss`。
6. [m7_batches.py](../src/adaptive_lora/m7_batches.py) → [m7_training.py](../src/adaptive_lora/m7_training.py) → [m7_session.py](../src/adaptive_lora/m7_session.py)。
7. 回到 [m7_experiment.py](../src/adaptive_lora/m7_experiment.py) 的 `evaluate`，再读任务评分函数。

### 第三轮：理解恢复与证据边界

读 [m7_checkpoint.py](../src/adaptive_lora/m7_checkpoint.py)，再按需要阅读相关 [tests/](../tests/) 和 [reports/](../reports/)。测试源码可作为行为示例阅读，**不需要执行**。本项目当前不要求补跑单测、N1 或 pilot。

每读一个函数，记录六件事：**输入结构、输出结构、模型/梯度状态、随机性、文件副作用、失败条件**。这样比只记函数名更容易建立完整理解。

## 3. 目录和模块地图

| 位置 | 作用 | 第一遍是否重点读 |
|---|---|---|
| [src/adaptive_lora/](../src/adaptive_lora/) | 算法、数据处理、训练、评估和保存逻辑 | 是 |
| [scripts/](../scripts/) | CLI、参数限制、环境设置、启动顺序 | 是，优先 M7 入口 |
| [configs/](../configs/) | 冻结实验协议与独立机器运行配置 | 是 |
| [tests/](../tests/) | 小型夹具和行为约束的可执行说明 | 第二/三轮按主题读 |
| [reports/](../reports/) | 分阶段证据、成功与失败记录 | 按需查证 |
| [requirements-windows-py312.txt](../requirements-windows-py312.txt) | 本地 Windows CPU 环境版本记录 | 注意与服务器区分 |
| [requirements-linux-cu124-m7.in](../requirements-linux-cu124-m7.in) | Linux/CUDA 直接依赖候选清单 | 不是完整传递依赖锁 |
| [pyproject.toml](../pyproject.toml) | 包名、Python 下限、src 布局与可选依赖 | 不是精确环境锁 |
| .cache/ | 本机临时驱动、部署日志和历史提取文本 | 不作为正式可移植入口；不应上传 |
| data/、models/、checkpoints/、results/ 等 | 被忽略的数据、模型或运行产物 | Git 仓库不等于完整实验备份 |

本地 CPU 记录使用 torch `2.15.0+cpu`；正式远端记录使用 Python `3.12.3`、torch `2.6.0+cu124`、Transformers `5.22.2`、PEFT `0.21.2`。不能把本地环境通过的事实外推为服务器 CUDA 的行为保证。

## 4. 正式入口与配置

### 4.1 调用层次

只读追踪以下调用关系即可，不必启动程序：

```text
scripts/m7_formal.sh
  prepare → run_m7_experiment.py prepare
  start   → run_m7_experiment.py calibrate --execute
            对 full、random_k、adaptive_k 逐一执行：
              train --execute --method ...
              evaluate --execute --method ...
            summarize

run_m7_experiment.py:main
  参数与输出目录检查
  load_context(profile)
  prepare   → prepare_data
  calibrate → setup_gpu → calibrate
  train     → setup_gpu → train → run_training_session
  evaluate  → setup_gpu → evaluate
  summarize → summarize
```

单次 Python CLI 只执行一个阶段；自动串联来自 shell 启动器。`set -euo pipefail` 使某阶段失败后不继续后面的阶段。启动器没有完整流程级的自动跳过或自动恢复功能。

入口使用 `-I`，再显式把本仓库 `src` 放入导入路径；这是为了不误用远端旧 editable 安装。设置离线环境变量以及 `local_files_only=True`，不会因为缺缓存而自动下载替代资源。

### 4.2 两份配置分别管什么

| 配置 | 主要字段 | 阅读重点 |
|---|---|---|
| [qwen2_5_1_5b_commonsense_r16.json](../configs/qwen2_5_1_5b_commonsense_r16.json) | 模型/数据 revision、源文件字节身份、抽样数与 seed、LoRA、batch、监督和评估协议 | `load_m7_config` 严格验证键和固定值；不是任意超参都能改的通用配置系统 |
| [m7_formal_autodl.json](../configs/m7_formal_autodl.json) | 既有 Python、数据根、snapshot、work_dir、审计指纹、SDPA、checkpoint 间隔 | 机器路径与数值 backend 单独记录，不悄改冻结协议 |

阅读时额外注意：

- `profile['python']` 是环境路径记录；shell 真正选择解释器的是 `M7_PYTHON`/启动器默认值，Python 程序不会根据该字段自动切换解释器。
- `skip_pretraining_tests` 是运行配置中的声明；正式入口本来就没有测试阶段，不是隐藏的测试开关。
- 当前执行层仍固定28层、N250、Top8等协议，只支持两个精确profile；总步数现由 `training_plan` 推导（batch64为468，batch256为117）。只改一个JSON仍不能把它变为通用模型训练器。
- `--execute` 是误启动保护，不是费用审批系统；不能把配置中 `confirmed` 当作运行授权。
- 已存在输出目录会被拒绝。完整实验已经跑过的 work_dir 不能简单再次 `start` 覆盖。

### 4.3 三种状态必须分开理解

| 操作 | 控制什么 | 不控制什么 |
|---|---|---|
| `model.eval()` / `model.train()` | dropout 等模块的行为模式 | 不自动冻结权重，也不自动开关 autograd |
| `parameter.requires_grad_(False)` | 该参数是否参与梯度求取 | 不意味着整个前向没有计算图 |
| `torch.no_grad()` / `inference_mode()` | 当前计算是否记录梯度 | 不替代正确的模块模式与参数白名单 |

校准：**eval + 全部参数冻结 + inference_mode**。训练：**train + 仅 adapter 可训练 + 开启 autograd**。评估：**eval + 全部参数冻结 + inference_mode**。

### 4.4 batch256新增路线：复用算法输入，而不是续训旧adapter

2026-11-22新增 [batch256协议配置](../configs/qwen2_5_1_5b_commonsense_r16_batch256.json)、[运行profile](../configs/m7_batch256_autodl.json) 和 [独立启动器](../scripts/m7_batch256.sh)。本地已实现并完成固定SHA部署、CPU prepare/reuse、正式训练与全量评估；测试NOT RUN。结果见[运行记录](../reports/m7_batch256_formal_run_20261122.md)，命令与边界见 [M7协议第6节](../M7_PROTOCOL.md#6-batch256对照已完成训练与评估)。

按下列顺序阅读，无需运行任何程序：

```text
load_context → 读取新profile及其固定的首轮reuse_source
  prepare → m7_reuse.prepare_inputs：原字节复制首轮四个prepared文件
  reuse-calibration → 复制旧概率/校准/selection，建立新身份；零模型前向
  train/evaluate → 固定首轮实际Full/Random8/Adaptive8层集合，使用新训练身份
  summarize → 新三方法汇总 + batch64/256差值；旧结果只读
```

- [m7_protocol.py](../src/adaptive_lora/m7_protocol.py) 的 `training_plan`：micro8、accumulation32、none/drop → 39步/epoch、117总步，checkpoint在39/78/117保存；实际使用/丢弃样本与首轮相同。
- [m7_reuse.py](../src/adaptive_lora/m7_reuse.py)：检查旧产物完成状态与来源快照，复制原字节，保留旧身份并另写新manifest/selection。不重新抽样、分词、选层或重评分，旧来源缺失即停。
- [m7_run_io.py](../src/adaptive_lora/m7_run_io.py)：文件字节hash、规范内容hash与严格JSON解析；哈希不是来源认证或语义去重。
- [m7_experiment.py](../src/adaptive_lora/m7_experiment.py)：读取新prepared/selection后，每方法仍从fresh基础模型、adapter和optimizer训练；最终训练游标和评估checkpoint改为按配置检查，不再只接受468。

“复用校准”指复用冻结基础模型的真实N250结果，**不是**把batch64训练后的adapter/AdamW状态改名为batch256。训练checkpoint仍要求完全相同的新实验身份；跨batch恢复拒绝。原训练引擎中的micro loss平均、AMP和安全组边界没有因本对照而更换数学定义。

## 5. 一条数据如何变成模型输入

### 5.1 先分清数据源、文本模板和监督字段

正式数据来自固定 revision 的 `AGI-Edgerunners/LLM-Adapters`，不是旧流程的 Alpaca 校准集。**使用 Alpaca 文本模板，不等于使用 Stanford Alpaca 数据集。**

正式数据流可以按以下顺序追踪：

```text
固定源 JSON + 来源字节身份
  → 已保存的抽样 audit / sampling 身份
  → 训练 10,000 条
      ├─ output → 训练答案监督
      └─ 从其中选定 250 条 → 仅 prompt → 校准
  → 八任务评估 7,500 条
      ├─ instruction / input → 独立评估输入
      └─ answer → 独立参考答案，生成后才加载评分
```

入口是 [prepare_data](../src/adaptive_lora/m7_experiment.py#L88)。继续读 [m7_dataset.py](../src/adaptive_lora/m7_dataset.py) 时，重点关注：

| 函数 | 职责 | 不能据此推导的结论 |
|---|---|---|
| `source_path` | 约束相对路径、路径穿越和符号链接 | 不是对数据文本语义的安全审查 |
| `read_verified_rows` | 核对源文件长度、Git blob 身份、SHA-256，再解析 JSON | 哈希相同不证明数据不存在预训练污染 |
| `sample_indices` | 用局部 `random.Random(seed)` 均匀不放回抽样 | 仅写 seed 不足以描述跨版本的完整抽样身份 |
| `selected_records` | 保存行位置、sample_id、行内容与 prompt 哈希 | sample_id 不是 benchmark 官方题号 |
| `audit_dataset` | 保存训练、校准、评估实际选中的索引和交集审计 | 不会自动排除语义改写或隐藏答案 |

本次固定训练总体为 170,420 条，从中抽 10,000 条；校准是这 10,000 条的子集。`prepare_data` 复用既有 audit 的位置索引，而不是每次重新随机抽一遍。源文件、行索引、revision、抽样环境与清单共同构成可追溯身份。

sample_id 的形式为：

```text
数据 revision : 源文件路径 : 零基原始行索引
```

不同文件中的同一道题可能有不同 ID，因此仅看 ID 不重叠不够。项目同时记录 prompt 字节和实际输入 token 身份的直接重叠；这些检查仍然不等于语义去重或预训练污染检测。

### 5.2 prompt 只到回答开始之前

读 [build_commonsense_prompt](../src/adaptive_lora/m7_protocol.py#L235)。它只接收 instruction/input，不接收训练 output 或评估 answer。无 input 时模板大意如下；实际空行、末尾换行以源码常量为准，不能手工“美化”后仍声称输入身份不变：

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
```

有 input 时会增加对应的 Input 段。它是**纯文本模板**，不是 `apply_chat_template` 生成的 Qwen system/user/assistant 对话。

注意两个不同边界：

- 训练需要把答案接在 prefix 后面，但 labels 只监督答案部分。
- 校准和评估只能使用 prefix；不能因为一条原始记录含答案，就把整行 JSON 序列化后送入模型。

### 5.3 tokenization 的三个分支

读 [m7_tokenization.py](../src/adaptive_lora/m7_tokenization.py)：

| 构造函数 | 输入给 tokenizer 的内容 | 长度处理 | 答案/EOS/labels |
|---|---|---|---|
| `build_supervised_example` | prefix + 训练 output | 整条右截断至 512，按 8 的倍数右 padding | 显式追加 EOS 后再截断；生成 labels |
| `build_calibration_input` | 只有 prefix | 右截断至 512 | 不追加答案或 EOS，不生成监督 labels |
| `build_evaluation_input` | 只有完整 prefix | 不截断、不 padding | 不追加答案或 EOS，不生成监督 labels |

三条路径均显式关闭 tokenizer 的自动 special tokens。评估保留完整题面是本次 `[复现决策]`；已有记录中最长评估 prefix 为 521 tokens，超过训练上限的样本会被标记，但不会偷偷截短。

训练构造还检查一个很容易忽略的 BPE 边界条件：

```text
tokenize(prefix) 必须恰好是 tokenize(prefix + answer) 的 token 前缀
```

不能默认“分别编码后拼接”等价于“拼接文本后编码”。若回答边界发生 token 合并，当前实现报错，不静默改监督位置，也不丢掉这条样本再补抽。

右截断之后若没有任何监督 token，同样报错。`eos_appended=True` 说明构造时追加过 EOS，**不表示截断后 EOS 一定还在**。

### 5.4 纸面追踪一条训练样本

下面是结构示意，不是实际 Qwen 分词结果。假设 prefix 为 3 个 token、答案为 2 个 token，再接 EOS，并 padding 到 8：

```text
位置               0     1     2     3     4     5      6      7
input_ids         p0    p1    p2    a0    a1    EOS    PAD    PAD
attention_mask     1     1     1     1     1     1      0      0
labels           -100  -100  -100   a0    a1    EOS   -100   -100
```

这里要能解释三件事：

1. prompt 虽然不计 loss，但仍参与上下文前向；屏蔽 labels 不等于删除输入。
2. 第一个答案 `a0` 的 label 在位置 3，由位置 2 的 logits 预测，详见第 8 章的 causal shift。
3. 该模型 `pad_token_id == eos_token_id == 151643`。区分真实 EOS 和 padding 靠结构与 `attention_mask`，不能用 `input_ids != pad_token_id` 重新造 mask，否则会把真实 EOS 一起屏蔽。

单条准备后的 input_ids/mask/labels 都是一维等长列表。进入 micro-batch 时，[collate_supervised_examples](../src/adaptive_lora/m7_tokenization.py#L231) 校验有效区间，先去掉单条已有的 padding，再按该批最长有效长度向上取 8 的倍数重新 padding。会话层再转成设备上的 `torch.long` 二维张量 `[B, S]`。

因此，512 是有效输入截断上限，不意味着所有 batch 都固定有 512 列；动态 padding 的 S 可以更短。

### 5.5 为什么 prepared 文件要分开

`prepare_data` 保存四份私有数据：训练、校准、评估输入、评估参考。最后的 manifest 记录各文件字节哈希和计数。

- 训练文件有 labels，是训练所需，不应当作为评估输入。
- 校准文件没有答案，重要性来自模型预测，不是正确答案概率。
- 评估输入与参考分开，生成阶段不需要读取参考。
- 准备阶段会核验参考标签是否合法，但正式生成函数在全部预测完成后才加载独立参考评分。

文件名带 `.private` 是用途提示，不是密码学隔离；权限、存储和发布边界仍由运行者负责。实际读取路径通过 `_prepared` / `_artifact` 再核对 manifest 与文件哈希，不能随意替换文件后接着训练。

## 6. 模型结构与校准选层

### 6.1 不要把旧默认值当成正式模型设置

[model_loader.py](../src/adaptive_lora/model_loader.py) 保留了 0.5B/24 层默认值。M7 在 [_base](../src/adaptive_lora/m7_experiment.py#L199) 中单独加载本地 1.5B、FP16、指定 Attention backend，并在结构发现与注入时显式传入 28 层。

正式模型的重要结构参数为：

| 项目 | 本次模型 |
|---|---:|
| Transformer block 数 | 28 |
| hidden size | 1,536 |
| query heads / KV heads | 12 / 2 |
| head dimension | 128 |
| Q 投影输出维度 | 1,536 |
| K、V 各自输出维度 | 256 |
| 模型 logits 词表维度 | 151,936 |

[discover_layer_modules](../src/adaptive_lora/model_loader.py#L53) 从真实模块树定位连续层列表、Attention、MLP 和 Q/K/V 投影，返回 `LayerModules`，其中同时保存路径与模块对象。典型路径类似 `model.layers.0.self_attn`，但代码不是只靠拼一串路径就假定结构正确。

结构发现与输出结构是两个问题：找到 Attention 模块，不代表已确认它返回 Tensor 还是 tuple；真实返回结构由模型结构记录及 hook 的运行时检查共同约束。`LayerModules` 是 frozen dataclass，也不意味着基础模型参数已经冻结。

### 6.2 logits 的哪个位置表示下一个 token

输入有效长度为 S 时，causal LM 在位置 `S-1` 的 logits 预测下一个 token，而不是用不存在的 logits 位置 S。

校准输入保存 `prediction_position`；有 padding 的通用实现用最后有效输入位置，不能一律取 padded 张量的最后一列。本次校准逐条输入，不依赖 batch padding 推断位置。

模型 logits 的常见形状为 `[B, S, V]`；当前取出的概率向量是某条样本、某个预测位置的 `[V]`。应把“序列中的位置”和“词表中的 token ID”分开理解。

### 6.3 算法的核心：始终测量原始 t*

按论文 Algorithm 1 / Section 4.3 / 公式 (5)，对每个校准输入 x：

\[
t^*(x)=\arg\max_t p_M(t\mid x),\qquad q(x)=p_M(t^*(x)\mid x).
\]

对第 l 层，分别独立消融 Attention 与 MLP：

\[
I_l=\frac{1}{N}\sum_{x=1}^{N}
\left(\left|q(x)-q_l^A(x)\right|+
      \left|q(x)-q_l^M(x)\right|\right).
\]

其中两次消融后的概率仍然是**同一个原始 token `t*`** 的概率。消融后 argmax 可以改变，但不能跟着换测量目标。

对应源码：

- [reference_prediction](../src/adaptive_lora/calibration.py#L34)：从未消融 logits 确定原 token；softmax 概率用 FP32 计算。
- [token_probability](../src/adaptive_lora/calibration.py#L46)：显式传入固定 token ID，不重新选 argmax。
- [aggregate_importance](../src/adaptive_lora/calibration.py#L65)：逐样本先计算两项绝对差，再对 N 求平均。
- [calibrate_model](../src/adaptive_lora/calibration.py#L193)：负责完整前向与作用域编排。

纸面例子：若 `q=0.60`、Attention 消融后同一 token 概率为 `0.40`、MLP 消融后为 `0.65`，该样本对这一层的贡献是 `0.20 + 0.05 = 0.25`。不能先把两次带符号变化相加得到 `0.15`，也不能先跨样本平均差值再取绝对值。

### 6.4 zero-ablation 到底改了什么

读 [zero_ablation](../src/adaptive_lora/ablation.py#L88) 和 `_zero_output`：

- 干预对象是 **Attention 模块输出**或 **MLP 模块输出**，不是 block 全输出，也不是训练时的 Q/K/V 目标投影。
- 主输出必须是三维 `[B, S, H]`。MLP 支持 Tensor；Attention 支持 Tensor，或首项为 Tensor 的普通 tuple/list。
- 对 tuple/list 只替换第一个主输出 Tensor，保留其他附加项；不是把整个返回值强行变成 Tensor。
- 用 `zeros_like` 构造替代输出，不原地清零可能与其他张量共享存储的输出。
- Attention 与 MLP 两次前向分别进入、退出 scope，不叠加两种消融。

对 pre-norm 残差块，可用以下概念式帮助理解：

```text
Attention 输出置零：残差支路仍然存在
MLP 输出置零：      只去掉 MLP 支路，前面的 Attention 仍正常
```

hook 安全边界同样是算法的一部分：校准要求已冻结、eval、关闭梯度；scope 用 `finally` 移除 handle 并解除登记，异常也不能留下 hook。正常前向还要求命中目标，正式校准要求每次恰好命中一次。同一模型禁止重叠消融 scope。

登记锁并不让一个共享模型支持任意并发前向；此处是串行、未 compile 的 PyTorch hook 路径。代码注释里的 eager 执行方式，也不等于 Attention backend 必须名为 `eager`；正式 profile 实际使用 `sdpa`。

### 6.5 一条样本为什么是 58 次前向

本次 L=28，`calibrate_model` 对每条样本执行：

```text
1 次未消融 baseline
28 × 2 次独立消融
1 次移除 hook 后的恢复前向
────────────────────────
58 次完整前向
```

N250 合计 14,500 次，其中用于 baseline/消融计分的为 14,250 次，额外恢复检查为 250 次。这不是训练 step 数。

恢复前向要求 logits 与该样本 baseline 精确相同；校准前后还核对基础参数字节指纹、无残留 hook 和无梯度。参数指纹不包括所有 buffers，不能把它扩大解释为对模型一切状态的证明。

校准阶段的 `on_sample` 写出 Python 数值记录，及时 flush 私有概率 JSONL，而不是保留计算图。

### 6.6 从分数到 Top8

[selection.py](../src/adaptive_lora/selection.py) 按 `(-score, layer_index)` 排序：

1. 分数高的优先。
2. 分数完全相同，零基层号小的优先。
3. Top-K 返回重要性排名顺序，而非层号升序。

正式 [calibrate](../src/adaptive_lora/m7_experiment.py#L217) 输出概率、汇总及 selection，并绑定基础参数指纹、prepared manifest 与校准文件身份。后续读取 selection 不重新校准，也不把一个手写的 8 层列表当作真实校准结果。

**本手册没有读取关机服务器上的实际 Top8 数组，因此不填写猜测层号。** 正式数组应查看那次运行的 selection 和训练 identity；不能拿历史 0.5B/Top7 结果替代。

## 7. 选择性 LoRA 注入

### 7.1 三个方法真正差在哪里

正式 [_training_objects](../src/adaptive_lora/m7_experiment.py#L275) 决定层集合：

| method | 层集合来源 | 可训练范围 |
|---|---|---|
| `full` | 全部零基层号 0–27 | 28 层 Q/K/V 的 LoRA A/B |
| `random_k` | 独立局部 RNG、固定 layer seed，无放回选 8 层 | 这 8 层 Q/K/V 的 LoRA A/B |
| `adaptive_k` | 已完成真实校准的 ranked Top8 | 这 8 层 Q/K/V 的 LoRA A/B |

这里 Full 指 **全层 LoRA**，不是全参数微调。三个方法都冻结基础模型，也都没有给 MLP 添加 LoRA。

每种方法都从 fresh、同身份基础模型建立 adapters 和优化器，不把 Full 训练后的模型继续拿去当 Random/Adaptive 的起点。选层 RNG 与训练 RNG 分开。相同训练 seed 不自动保证不同目标集合里所有同名 A 矩阵初值逐位相同，因为注入集合不同会改变随机数消耗。

### 7.2 从 LoRA 公式读懂张量形状

对一个输入维度 `d_in`、输出维度 `d_out` 的 Linear，LoRA 增量为：

\[
\Delta W=\frac{\alpha}{r}BA,\quad
A\in\mathbb{R}^{r\times d_{in}},\quad
B\in\mathbb{R}^{d_{out}\times r}.
\]

本次 `r=16`、`alpha=32`，scale 为 2。标准初始化中 A 随机、B 为零，因此刚注入时增量为零；不能推导“第一步每个 A 都应有非零梯度”。

Qwen 使用 GQA，K/V 输出维度比 Q 小。单层 Q/K/V 的可训练元素数为：

\[
16\left[(1536+1536)+2(1536+256)\right]=106,496.
\]

所以当前配置对应：

- Full28：`28 × 106,496 = 2,981,888`。
- Random8 / Adaptive8：`8 × 106,496 = 851,968`。
- K8 为 Full 的 `2/7 ≈ 28.57%`，即少约 71.43%；Full 参数量是其 3.5 倍。

这只是 A/B 元素数，不是总模型参数量，也不是 GPU 总显存。正式报告仍以实际 `audit_lora` 统计为准，而不只靠纸面公式。

### 7.3 注入不是用模糊字符串搜一遍

读 [attach_selective_lora](../src/adaptive_lora/trainer.py#L76)：

1. 要求 fresh CPU 模型，无已有 adapter、hook 或残留梯度；不能处于 inference_mode。
2. 根据真实结构发现得到所选层 Q/K/V 完整路径。
3. 用转义并带首尾锚定的目标正则，避免层 1 意外匹配层 10/11。
4. 冻结全部基础参数，用 PEFT 注入标准 LoRA：dropout=0、bias=none，无 DoRA/RSLoRA/modules_to_save。
5. 保留注入前基础参数对象与规范名称，用于后续核对 PEFT 包装前后是否改了基础字节。

selection 的 ranked 顺序在这里规范为层号升序后注入。这是**同一层集合的不同表示**，不是重新排名；因此比较 identity 时要看字段规定的是 ranked 还是 ascending。

### 7.4 audit_lora 检查的是对象和白名单

[audit_lora](../src/adaptive_lora/trainer.py#L114) 不只检查参数名里是否有 `lora`。它验证真实 LoraLayer 集合、完整目标路径、A/B 形状、scale，以及基础/adapter 参数对象是否恰好覆盖模型全部参数。

关键不变量是：

```text
requires_grad=True 的对象集合 == 选中 Q/K/V 的 A/B 对象集合
基础参数 requires_grad=False，且不应有 grad
```

M7 进一步要求 adapter master 为 FP32，再把模型移动到 CUDA。基础 FP16、adapter FP32 与 autocast 的计算精度是三件不同的事。冻结基础权重并不意味着训练时可以给整个模型前向套 no_grad：梯度还需要经过冻结的计算到达前面层的可训练 adapter。

## 8. 训练循环与梯度累积

### 8.1 先找清三个层次

```text
m7_experiment.train
  构造基础模型、adapters、AdamW、AMP 与身份
    → m7_session.run_training_session
        管 epoch、样本顺序、游标、日志与 checkpoint
          → m7_training.run_accumulation
              管 micro-batch backward 和组末 optimizer 更新
                → trainer.causal_loss
```

对应阅读入口：[train](../src/adaptive_lora/m7_experiment.py#L315)、[run_training_session](../src/adaptive_lora/m7_session.py#L45)、[run_accumulation](../src/adaptive_lora/m7_training.py#L196)、[causal_loss](../src/adaptive_lora/trainer.py#L231)。不要把历史 `train_smoke` 当成 M7 正式训练循环。

### 8.2 468 步是怎样算出来的

本次 `training_order=none`，每个 epoch 保持 prepared 清单顺序。micro-batch=8、累积=8、尾组 drop：

```text
10,000 条 / 8 条每 micro-batch = 1,250 个 micro-batch
1,250 = 156 个完整累积组 × 8 + 2 个剩余 micro-batch
每 epoch 使用 156 × 8 × 8 = 9,984 条
每 epoch 丢弃最后 2 × 8 = 16 条
3 epochs × 156 = 468 次 optimizer 更新
```

要区分两种 drop：

- 切 micro-batch 时，末尾样本不足 8 条。
- micro-batch 已完整，但剩余数量不足一个 8-micro-batch 累积组。

当前 10,000 能整除 8，丢弃来自第二层。由于不 shuffle，3 epochs 丢的是**同一批 16 个不同样本**，合计 48 个“样本-次”，不是 48 个不同样本。实际参与更新的样本访问总数是 `9,984 × 3 = 29,952`。

[drop_manifest.private.json 的写出逻辑](../src/adaptive_lora/m7_session.py) 保存被丢弃的 sample_id。冻结配置中旧 decision 文字对“48 条”的表述容易误读，应按上述算术与实际清单解释；本手册不因此改动配置或其哈希。

`m7_batches` 提供了一些其他顺序/尾组策略的辅助函数，但正式会话目前只接受 none/drop。看到辅助函数支持某参数，不代表正式入口已支持它。

### 8.3 loss 为什么要错开一个位置

模型输出 logits 为 `[B, S, V]`，labels 为 `[B, S]`。`causal_loss` 配对：

```text
logits[:, :-1, :] ↔ labels[:, 1:]
```

所以第 5 章例子中，位置 2 的 logits 预测位置 3 的第一个答案 token。答案和 EOS 参与交叉熵；prompt 和 padding 由 `ignore_index=-100` 排除。

当前实现把 logits 转 FP32 算交叉熵；检查 target 范围、至少一个有效监督以及 logits 有限。不要再对 labels 预先 shift 一次，否则会错移两个位置。

### 8.4 一个完整累积组发生什么

[run_accumulation](../src/adaptive_lora/m7_training.py#L196) 的核心顺序是：

```text
组开始：zero_grad(set_to_none=True)
对每个 micro-batch：
  autocast 下前向 → scalar loss
  scaler.scale(loss / 本组实际 micro-batch 数).backward()
组结束：
  scaler.unscale_(optimizer)
  检查梯度存在、有限且整体非零，计算梯度范数
  scaler.step(optimizer)
  scaler.update()
  检查更新后权重有限，记录组统计
finally：清理梯度
```

正式组大小始终为 8。不是每个 micro-batch 都做 optimizer.step，也不做梯度裁剪或 scheduler 更新。标准 B=0 初始化下，某个梯度张量全零可以正常出现；保护拒绝的是缺失梯度、非有限梯度或整体全零，而不是要求每个元素都非零。

本实现还有一个需要明确的归一化约定：每个 micro-batch 的 CE 先对其有效监督 token 求平均，再对 micro-batch loss 求平均。若各 micro-batch 的监督 token 数不同，**平均多个 micro 的均值，不等于把全部有效 token 合并后求一个全局均值**。

这是理解“梯度累积等价大 batch”的边界，不是本轮修改算法的建议；论文没有公开到这一层的全部 reduction 细节，不能把此约定写成作者原实现事实。

### 8.5 精度、优化器和异常

本次正式路径：

| 对象/操作 | 设置 |
|---|---|
| 基础权重 | FP16，冻结 |
| LoRA master | FP32，可训练 |
| 前向计算 | CUDA FP16 autocast |
| loss | logits 转 FP32 后 CE |
| 梯度缩放 | FP16 GradScaler |
| 优化器 | AdamW，lr=1e-4，weight_decay=0.01，betas=(0.9, 0.999)，eps=1e-8 |
| 其他 | 无量化、warmup、scheduler、gradient clipping |

这里发现非有限梯度会在 step 前报错，不能把它理解成“GradScaler 会自动降 scale、跳过后持续训练”的通用策略。失败清理梯度，不回滚此前已经完成的更新，也不自动改 batch、精度或重试。

### 8.6 会话层为什么逐组调用引擎

会话每次把一个完整组交给训练引擎。引擎返回时 finally 已清空梯度，会话随后才推进游标、写 step 记录和保存 checkpoint。引擎内部 `on_step` 回调发生时梯度还在，不能把它直接当成安全保存点。

会话的 `max_steps` 是**本次会话最多新增多少步**，不是 global_step 的目标终点；epoch 计划也会限制结束。正式首次运行新增 468 步并完成 3 epochs，最后还要通过参数白名单与基础字节核对，`train` 才写正式 result。

单卡有效样本 batch=64。论文 Appendix C.2 还写了 4 卡 DDP、总有效 batch=256；相同 epochs 不等于相同 optimizer 更新数。不能声称论文也跑了 468 步，更不能用本模型不存在的 BatchNorm 统计变化解释这种差异。

## 9. checkpoint 与断点恢复

### 9.1 两种 checkpoint 不要混用

| 模块 | 保存目标 | 能否据此恢复训练进度 |
|---|---|---|
| [checkpoint.py](../src/adaptive_lora/checkpoint.py) | 旧 M5/M6 adapter-only 推理保存，含 adapter 配置、权重及完成标记 | 不含 optimizer/RNG，不能精确续训 |
| [m7_checkpoint.py](../src/adaptive_lora/m7_checkpoint.py) | M7 adapter、AdamW、GradScaler、默认 RNG、训练身份和游标 | 在限定的 fresh 对象、同身份与环境前提下恢复 |

M7 没有把基础权重复制进每个 checkpoint。恢复仍依赖同 revision、同精度、同字节基础模型；它也不是一个可直接用任意 `PeftModel.from_pretrained` 加载的标准 adapter 导出目录。

M7 checkpoint 目录只有两份文件：

```text
checkpoint-step-000468/
  state.safetensors   # adapter、优化器和相关状态中的张量
  checkpoint.json     # 结构、身份、位置、哈希；最后写入的完成标记
```

张量放 safetensors，其他状态用显式类型标签编码到严格 JSON，不用 pickle。tuple、整数 dict key 与 list/string key 有不同语义，所以不能简单把 optimizer/RNG 对象直接转普通 JSON 后当成等价恢复。

### 9.2 保存点为什么必须在完整累积组之后

保存点必须满足：

1. 当前累积组的全部 micro-batch 已 backward。
2. optimizer 已更新，GradScaler 已 update。
3. 已 `zero_grad(set_to_none=True)`，没有待累积梯度。
4. epoch / next_micro_batch / global_step 描述的是同一个逻辑进度。

若在一个累积组中间保存，仅保存权重和 optimizer 不足以复现余下梯度；当前格式明确不支持这种保存方式。

会话按每 156 步保存一次，正式运行产生 156、312、468 三个 checkpoint。保存函数拒绝覆盖已有目录，先写张量，再写完成标记；失败保留部分目录，不自动删除或重试。仅看到目录或张量文件存在，不代表 checkpoint 已完成。

### 9.3 用游标还原“下一步从哪读”

游标含三个字段：

| 字段 | 含义 |
|---|---|
| `epoch` | 下一步所属 epoch，从 1 开始；全部结束用 epochs+1 |
| `next_micro_batch` | 该 epoch 中下一批的零基位置，不是样本索引 |
| `global_step` | 已完成的 optimizer 更新总数，不是 micro-batch 数 |

对本次每 epoch 156 个组、每组 8 个 micro-batch 的设置：

```text
刚开始：              epoch=1, next_micro_batch=0, global_step=0
第一 epoch 完成后：   epoch=2, next_micro_batch=0, global_step=156
三个 epoch 全部完成： epoch=4, next_micro_batch=0, global_step=468
```

`next_micro_batch` 必须在完整组边界，global_step 必须与 epoch/游标算术一致。会话还会把旧的“epoch 末尾游标”正规化为下一 epoch 的 0，不应把 `epoch=4` 误读成训练了四轮。

### 9.4 恢复不是只 load 两个矩阵

读 [restore_training_checkpoint](../src/adaptive_lora/m7_checkpoint.py#L285)，再回到 [会话恢复调用处](../src/adaptive_lora/m7_session.py)。流程是：

```text
fresh 基础模型 → fresh 同目标 adapters → fresh 空 AdamW / scaler
  → 重建相同样本与 batch 计划
  → 核对身份、依赖、设备、有序参数、文件哈希与全部状态格式
  → 复制 adapter，装入 optimizer / scaler
  → 最后恢复默认 RNG
  → 从保存的下一 micro-batch 继续
```

参数顺序必须逐项一致，不能只看“都是某种形状”就配对 optimizer 状态。相同 shape 的两个投影也可能对应完全不同的历史动量。

身份除了模型 revision，还绑定基础指纹、协议/抽样、顺序、监督张量、所选层、精度、backend 与实现等。[supervised_examples_sha256](../src/adaptive_lora/m7_session.py#L29) 对有序监督内容做流式散列，防止“sample_id 没变，但 labels 已换掉”仍被当成同一训练。

RNG 包含 Python、NumPy legacy 全局状态、Torch CPU 及当前单 CUDA 设备。恢复 RNG 必须放最后；之后再 seed、初始化随机层或额外消费这些 RNG，就会偏移续训随机流。

### 9.5 该机制不保证什么

- 不保存基础参数、所有 buffers、模块 training flags、独立 Generator、DataLoader worker、DDP 或 scheduler 状态。
- 不保证跨硬件、跨依赖版本、任意 CUDA 算子的逐位确定性。
- 内部哈希是一致性检查，不是外部来源签名。
- 历史 CPU 微型 Qwen 精确恢复用例，不等于做过本次 1.5B CUDA 的中断续训对照。
- 本次正式三方法没有中断续训；评估确实从最终训练 checkpoint 恢复，但这也不替代 CUDA 连续训练与续跑的对照实验。

CLI 支持显式 `--resume` 与新 `--output`，不在原目录原地续写；具体参数见 [M7_PROTOCOL.md](../M7_PROTOCOL.md)。标准 `summarize` 读取 profile 的标准方法目录，不会自动发现任意自定义恢复输出。更换路径还会涉及 profile/身份哈希，不能靠随意编辑 profile 把旧 checkpoint 当作新实验输入。

## 10. 生成、答案解析与评分

### 10.1 先恢复，再冻结全部参数

正式入口是 [evaluate](../src/adaptive_lora/m7_experiment.py#L402)，并不调用旧 [evaluation.py](../src/adaptive_lora/evaluation.py) 的 CPU smoke 生成器。

它读取训练结果与 prepared 身份，建立 fresh 模型/LoRA/optimizer/scaler，恢复完整训练 checkpoint，要求最后位置为 epoch=4、cursor=0、global_step=468。随后冻结所有参数并 eval，才进入生成。

评估前后核对基础参数与 adapter 指纹，确保评估没有更新权重。虽然只为推理建立 optimizer 看起来较重，这是当前复用完整恢复格式的执行方式，不应误认为评估又在训练。

### 10.2 _greedy 的实际计算方式

读 [_greedy](../src/adaptive_lora/m7_experiment.py#L379)：

- 单样本输入，无 padding，mask 必须全 1。
- `inference_mode` + CUDA FP16 autocast。
- 每次把完整的“prefix + 已生成 token”重新送入模型。
- `use_cache=False`，没有 KV cache。
- `logits_to_keep=1`，取最后位置的词表 logits，检查有限后 argmax。
- 最多生成 32 tokens；生成 EOS 就停止。

`logits_to_keep=1` 只减少输出 logits 的序列维，不等于开启缓存，也不等于只有一个词表候选。`argmax` 不采样，不使用 temperature/top-p 随机解码。

这段实现简单直接，但不是高吞吐批量评估器。完整前缀逐 token 重算可以说明其计算结构；没有独立 profiling，不能把所有耗时或方法间耗时差异都归因于这一点。

### 10.3 解析器只看续文

decode 只使用 generated token IDs，开启 `skip_special_tokens=True`、关闭 cleanup spaces；原 prompt 不加入待解析字符串。

这一点尤其重要：题面可能已经列出全部选项标签。若把 prompt 和答案一起交给标签解析器，解析器会同时看到多个选项，导致假冲突，甚至造成错误评分。

任务标签定义在 [TASK_LABELS](../src/adaptive_lora/m7_protocol.py#L15)：

| task | 合法标签 |
|---|---|
| boolq | true / false |
| piqa | solution1 / solution2 |
| social_i_qa | answer1 / answer2 / answer3 |
| hellaswag | ending1 / ending2 / ending3 / ending4 |
| winogrande | option1 / option2 |
| ARC-Easy、ARC-Challenge | answer1 … answer5 |
| openbookqa | answer1 … answer4 |

[extract_commonsense_answer](../src/adaptive_lora/m7_protocol.py#L251) 对续文 casefold，用合法标签与词边界匹配：

| PIQA 生成文本示意 | 解析 |
|---|---|
| `Solution1` | 合法 solution1 |
| `I choose solution1. solution1` | 重复同一标签，仍唯一 |
| `solution1 or solution2` | 两个不同合法标签，ambiguous |
| `solution10` | 不因子串 solution1 而误匹配 |
| `The first choice.` | 没有合法标签，no_label |

这些只是纸面示例，没有在本轮执行。当前保守解析协议是 `[复现决策]`：论文 Appendix C.3 提到任务答案抽取，但未公开到此处全部正则、冲突和标点规则，不能声称逐行复刻作者评分器。

### 10.4 评分与宏平均

全部任务预测生成完后，`evaluate` 才读取独立 references。然后 [score_commonsense](../src/adaptive_lora/m7_protocol.py#L278) 按唯一 sample_id 连接预测和参考，要求双方完全对应。

无标签和冲突标签都计错，**分母不变**；不能删掉模型没按格式回答的样本再算 accuracy。

每任务：

\[
\mathrm{Accuracy}_{task}=\frac{correct_{task}}{total_{task}}.
\]

[aggregate_commonsense](../src/adaptive_lora/m7_protocol.py#L299) 要求八任务齐全并等权宏平均：

\[
\mathrm{MacroAccuracy}=\frac{1}{8}\sum_{task=1}^{8}\mathrm{Accuracy}_{task}.
\]

七任务各 1,000 条，OpenBookQA 为 500 条。因此每道 OpenBookQA 题对宏平均的权重是其他任务单题的两倍；八任务 accuracy 平均和“总正确数 / 7,500”不是同一个指标。

M0–M6 的 `smoke_exact_match_strip_only_not_paper_accuracy` 则只做极短合成回答的 strip 后完全匹配；不能拿它和这里的标签 accuracy 混成一张正式效果表。

## 11. 产物、日志和耗时如何阅读

### 11.1 先看目录，再看完成标记

本次正式 work 位于服务器：

```text
/root/autodl-tmp/adaptive-lora-m7-pretraining-20261116-01/formal-ready-01/work
```

下面是阅读索引，不表示这些私有产物已经复制到了本地：

```text
work/
  prepared/
    manifest.json
    train.private.json
    calibration.private.json
    evaluation_inputs.private.json
    evaluation_references.private.json
  calibration/
    probabilities.private.jsonl
    calibration.private.json
    selection.json
    summary.json
  train-{full,random_k,adaptive_k}/
    identity.json
    drop_manifest.private.json
    steps.jsonl
    checkpoint-step-000156/
    checkpoint-step-000312/
    checkpoint-step-000468/
      checkpoint.json
      state.safetensors
    summary.json
    result.json
  eval-{full,random_k,adaptive_k}/
    predictions.private.jsonl
    scores.private.json
    metrics.json
  comparison/
    summary.json
    comparison.csv
  experiment_start_01.log
```

花括号表示三份方法目录，并非实际目录名。遇到中断时可能还有 failure 标记或不完整目录，不能删掉它们后假装一次成功运行。

按以下顺序找证据：

| 想确认什么 | 优先看什么 | 哪种迹象还不够 |
|---|---|---|
| 固定数据是否装配完 | prepared manifest 状态、计数、文件哈希 | 目录存在 |
| 校准是否完成 | summary、selection、N 与前向计数 | 只写出了部分概率 JSONL |
| 训练是否完成 | result、会话 summary 的 `all_epochs_complete`、global_step=468、最终 checkpoint | 某一步 loss 有限，或出现第一个 checkpoint |
| 评估是否完成 | 最终 metrics 的完成状态、八任务计数及评分 | prediction 文件非空或刚够若干行 |
| 三方法能否汇总 | comparison summary / CSV 与方法身份 | shell 进程已退出 |

进程退出可能是成功也可能是失败，GPU 归零也一样；必须结合完成标记和返回状态判断。

### 11.2 为什么日志可能暂时没有新行

校准私有记录逐样本 flush，stdout 每 10 条输出一次进度；训练逐 optimizer 组写 step；评估私有预测逐题写出，但 stdout 通常到一个任务完成才汇报。

所以评估日志较长时间没有新任务行，不足以单独判断挂起；反过来，看到一行任务完成也不说明全部 7,500 条已评分。完整题面、token 和预测属于私有结果，检查进度时应优先读取计数和公开汇总，而不是把原文贴到公开日志。

本轮服务器已关闭，不为编写手册连接、启动或查询它。

### 11.3 各种 SHA 代表的对象不同

| 身份 | 计算对象/作用 | 重要局限 |
|---|---|---|
| Git commit SHA | 一次源码提交 | 不包含未跟踪文件、模型、完整环境或远端私有结果 |
| `file_sha` | 文件原始字节 | 改空白也会变，不是 JSON 语义哈希 |
| `canonical_sha` / 协议哈希 | 规定编码方式的 JSON 内容 | 必须比较同一编码协议；不能混用所有叫 sha256 的字段 |
| sampling 身份 | 抽样清单及其约定 | seed 相同不等于清单相同 |
| 基础参数指纹 | 规范名称、dtype、shape、参数原始字节 | 不覆盖所有 buffers，不认证模型发布者 |
| 监督张量身份 | 顺序、sample_id、input/mask/labels 等 | 防直接内容替换，不检查语义或任务合理性 |
| implementation 指纹 | 执行层记录的包内 Python 源文件内容映射 | 不是整仓库和所有依赖的全量指纹 |

[_run_identity](../src/adaptive_lora/m7_experiment.py#L68) 记录 Git HEAD/dirty 与包内 `.py` 的聚合指纹。它没有覆盖所有 scripts、环境 wheel、硬件或外部文件，所以应与配置、环境和输入身份一起读，不应当当作一枚“完全可复现证明”。

### 11.4 时间字段的边界

| 阶段 | 当前记录方式 | 不包含/不能声称什么 |
|---|---|---|
| 校准 | summary 的 elapsed；从模型加载、迁移、结构发现之后开始 | 不等于整个校准命令墙钟 |
| 训练 | 会话 `elapsed_seconds`；循环、checkpoint 写入及最后审计等 | 不含模型加载、LoRA 初始化及多数前置验证，也不含评估 |
| 单组训练 | CUDA 同步包围的 optimizer 组耗时 | 不等于完整启动/加载/存盘摊销 |
| 评估 | 当前 metrics 没有专用 elapsed 字段 | 不能从源码读出某次评估的精确秒数 |
| 全流程 | 启动/结束日志或时间戳的跨度 | 不能代替各阶段各自的精确计时 |

已有运行记录里的训练 session 约为 Full 777.09 秒、Random 691.86 秒、Adaptive 691.51 秒，三者合计约 36 分钟。全流程约 2 小时 28 分钟包含校准、加载、训练、评估和 I/O，不应都称为训练时间。

此前按目录创建/metrics 修改时间推算的评估分钟数只属粗估，不是程序记录的精确耗时，文件复制或修改也可能影响时间戳。服务器关闭后，只能从已经保存的记录读到已有信息，不能补出当时没有记录的计时。

### 11.5 显存与备份的边界

训练结果记录 peak allocated / reserved 等 CUDA 字节统计。`allocated`、`reserved` 与 `nvidia-smi` 进程占用不是同一概念；换算 GiB 应除以 `1024³`，换算十进制 GB 则除以 `10⁹`，不能混标单位。Full 冻结的基础模型、激活和前后层计算仍存在，adapter 少 71% 不代表显存或耗时也少 71%。

GitHub 上的代码和结果文字不是远端 checkpoint/私有结果的完整备份。关闭实例与销毁实例、平台存储到期是不同操作；本手册不保证数据盘永久保留，也不自动传回原始数据或发布权重。

## 12. 如何正确理解本次结果

### 12.1 先陈述观测，不先编机制

按既有正式结果记录，八任务宏平均如下；[REPRO_PLAN.md](../REPRO_PLAN.md#正式实验结果2026-11-16-完成) 展示了四舍五入值与逐任务分数：

| 方法 | 宏平均 accuracy | 可训练元素 |
|---|---:|---:|
| Full28 | 73.025% | 2,981,888 |
| Random8 | 70.1375% | 851,968 |
| Adaptive8 | 69.950% | 851,968 |

本轮仅整理既有记录，没有重新读取服务器原始结果或独立复算整套评分。由这些值可以说：

- 本次观测排序是 Full > Random > Adaptive。
- Adaptive 比 Random 低 **0.1875 个百分点**，约 0.19pp。
- Adaptive 比 Full 低 **3.075 个百分点**。
- Random 与 Adaptive 可训练参数量相同；二者与 Full 不是同参数预算。

不能从一个 seed、一个随机层集合直接推导“Adaptive 一般显著更差”“随机层必然更优”或论文方法无效。

### 12.2 和论文比较时，哪些话成立

论文 Table 1 / Section 5.1 的 rank16 记录为 Full 56.9、Adaptive 59.1。本地绝对 accuracy 反而更高；真正未复现的是**Adaptive 相对于 Full 的优势及相应数值水平**，不能简单说“本地整体准确率低于论文”。这只是数值对照，不说明本地实验优于论文：实际样本与完整评分协议尚未证实逐项一致。

论文主比较本就使用全 28 层与选 8 层、同 rank 的 Q/K/V LoRA，Section 4.5 讨论了约 3.5 倍容量差异。因此不能用“我们没做同预算，论文做了同预算”解释差距。

论文 Section 5.4 的 Random / Sequential / Reverse 选层消融是 Alpaca-ZH 的 PPL 场景，不是本项目这张八任务 accuracy 三方法表的逐项复刻。本项目 Random8 是帮助解释选层作用的额外工程对照，不能把它的分数冒充作者原表结果。

这些论文数值与场景来自已有原文提取节选及规格记录；本轮无法渲染 PDF，引用不等于重新目视核验了原表全部列。

### 12.3 已知差异、未定义细节与未知原因

| 类型 | 具体内容 | 当前能得出的结论 |
|---|---|---|
| 明确设置差异 | 单卡有效 batch64；论文 Appendix C.2 为 4 卡总256 | 更新规模不同，尚无因果隔离 |
| 明确实现选择 | SDPA、冻结基础 FP16、FP32 adapter、当前 AMP 路径 | 是本次运行设置，不是作者全部数值实现的还原 |
| 复现决策 | 数据 revision/实际抽样、纯文本模板、none/drop、标签冲突处理、评估不截断等 | 能追溯本次做法，不能假定与作者逐样本逐 token 相同 |
| 论文未完全披露 | loss reduction、完整生成/抽取脚本、部分预处理和随机细节 | 不能凭空补成论文事实 |
| 尚未定位 | 造成排名与论文不同的主要原因 | 现有结果不足以确认 |

需要明确撤回而不是继续沿用的解释：

- **不是**“M7 用 Alpaca 校准、常识任务评估”：校准来自同一常识训练子集，Alpaca 在这里主要指模板。
- **不是**“论文可能用了更大校准集”：这项主实验明确采用 N250，本次也为 N250。
- **不能断言**“Random 分布更均匀、Adaptive 只选早层而过拟合”：本手册未读取实际 Top8，且没有相应机制证据。
- **不能断言**“只是 batch 或 seed 的正常波动”：它们是可能影响因素，不是已经确认的原因。
- **不能因为** loss 有限、基础权重没变、流程跑完，就证明数据与评分完全正确或实现没有其他缺陷。

旧 FP16/eager baseline 失败仍是失败。正式 SDPA 运行完成说明该运行完成了受保护计算，不表示已经定位旧 eager 的首个异常算子，也不表示做过受控 backend 因果对照。

这里的阅读目标是形成一份“证据支持什么、还不支持什么”的清单，不自动启动新 seed、对照实验、数值诊断或训练。

## 13. 历史流程、测试与可追溯性

### 13.1 旧模块各自在哪条线上

| 模块 | 角色 | 与 M7 的关系 |
|---|---|---|
| [data.py](../src/adaptive_lora/data.py) | 旧校准 prompt / 数据身份工具 | 不能拿旧 chat/system 输入替代 M7 纯文本输入 |
| [model_loader.py](../src/adaptive_lora/model_loader.py) | 旧加载默认值 + 通用结构发现 | M7 复用结构发现，另建 `_base` 加载 |
| [ablation.py](../src/adaptive_lora/ablation.py)、[calibration.py](../src/adaptive_lora/calibration.py)、[selection.py](../src/adaptive_lora/selection.py) | zero-ablation、固定 token 计分、Top-K | M7 核心复用 |
| [trainer.py](../src/adaptive_lora/trainer.py) | 选择性注入/审计/loss + 旧训练辅助 | 复用前者，不用旧监督构造和 `train_smoke` |
| [checkpoint.py](../src/adaptive_lora/checkpoint.py) | adapter-only 保存/推理恢复 | 不等于 M7 完整训练 checkpoint |
| [baselines.py](../src/adaptive_lora/baselines.py) | 旧三方法层集合计划 | M7 在 `_training_objects` 自己决定集合 |
| [protocol.py](../src/adaptive_lora/protocol.py) | M6 合成数据、共享配置、直接重叠审计 | 不等于正式 `m7_protocol` |
| [evaluation.py](../src/adaptive_lora/evaluation.py) | CPU 有界生成、strip-only exact match | 不用于正式八任务生成/评分 |
| [comparison.py](../src/adaptive_lora/comparison.py)、[comparison_io.py](../src/adaptive_lora/comparison_io.py) | M6 统一短训练、汇总与来源记录 | 不能把旧0.5B/N30结果读成 M7 结果 |
| [artifacts.py](../src/adaptive_lora/artifacts.py) | 拒覆盖 JSON 写入及旧图表生成 | M7 复用 `write_json`；不会自动生成旧 HTML/SVG 图表 |

特别注意两个同名函数：`trainer.build_supervised_example` 是旧 smoke 构造；`m7_tokenization.build_supervised_example` 才是正式监督/截断/padding 路径。判断调用者的 import，不能只搜函数名。

### 13.2 把测试当成行为说明来读

下表是**阅读导航，不是本轮测试结果**。当前按用户要求不执行测试，也不恢复 N1/pilot 等前置。

| 主题 | 建议阅读 | 重点问题 |
|---|---|---|
| hook 生命周期 | [test_ablation.py](../tests/test_ablation.py) | 是否只替换支路输出？异常如何移除 hook？ |
| 固定 token 与数学 | [test_calibration.py](../tests/test_calibration.py) | 消融后 argmax 变了，为什么还测原 token？ |
| 排名规则 | [test_selection.py](../tests/test_selection.py) | 并列怎么排？Top-K 返回哪种顺序？ |
| LoRA 白名单 | [test_lora_targets.py](../tests/test_lora_targets.py) | 层 1 与 10/11 如何区分？B=0 有什么含义？ |
| causal shift | [test_trainer.py](../tests/test_trainer.py) | 哪个 logits 预测第一个答案 token？ |
| 正式分词与批处理 | [test_m7_tokenization.py](../tests/test_m7_tokenization.py)、[test_m7_batches.py](../tests/test_m7_batches.py) | pad==EOS 怎么处理？两层 drop 如何区分？ |
| AMP/累积约定 | [test_m7_training.py](../tests/test_m7_training.py) | 验证的是 micro loss 的均值，还是任意 token 加权大 batch？ |
| 完整训练状态 | [test_m7_checkpoint.py](../tests/test_m7_checkpoint.py) | 参数顺序、RNG、完成标记和 fresh optimizer 为什么重要？ |
| 会话跨 epoch | [test_m7_session.py](../tests/test_m7_session.py) | 连续/恢复的访问顺序和游标怎样比较？ |
| 模板、答案和宏平均 | [test_m7_protocol.py](../tests/test_m7_protocol.py) | 冲突标签计错后分母变不变？macro 为什么不是 micro？ |

读夹具时要同时读模块 docstring，确认它模拟到了哪一步。例如：

- `test_calibration` 的受控概率模型会执行真实 PyTorch hook，但不是实际 Qwen Attention 数值计算。
- `test_m7_session` 使用微型 Qwen、真实 PEFT/AdamW、CPU、合成数据，并故意设置 dropout 观察 RNG；不是 1.5B/FP16/CUDA 性能或数值验证。
- checkpoint 中的 tiny-model 恢复对照，也不等于已经进行正式单 CUDA 中断续跑对照。

旧记录中的 335 项本地回归属于正式执行入口新增之前的阶段，不能外推为覆盖完整新 `m7_experiment` 流程。测试数量、CPU/GPU、模型规模、源码 SHA 和跳过项应一起读；本轮所有测试均为 **NOT RUN**。

### 13.3 历史报告与正式结果如何拼起来

建议按问题查证，不必把所有部署细节背下来：

| 问题 | 资料 |
|---|---|
| 原始模块结构/返回值怎么确认 | [M1](../reports/m1_validation.md)、[1.5B 结构记录](../reports/m7_structure_1_5b_20261116.md) |
| 数据来自哪里、抽样身份如何固定 | [数据审计](../reports/m7_data_gate_pass_20261115.md) |
| 真实 tokenizer 边界、长度与 EOS 如何处理 | [真实分词记录](../reports/m7_tokenization_1_5b_20261116.md) |
| 评估不截断的决定 | [协议修订](../reports/m7_protocol_revision_20261116.md) |
| none/drop 和实际 batch 组装 | [末组策略](../reports/m7_partial_group_decision_20261116.md)、[真实装配记录](../reports/m7_real_batch_assembly_20261116.md) |
| 完整 checkpoint 的能力边界 | [checkpoint 记录](../reports/m7_training_checkpoint_20261116.md) |
| 旧首条 CUDA baseline 为什么停了 | [失败报告](../reports/m7_cuda_calibration_failure_20261116.md)；注意“可能机制”不是已定位根因 |
| 正式入口、运行与结果 | [M7 协议](../M7_PROTOCOL.md)、[正式结果节](../REPRO_PLAN.md#正式实验结果2026-11-16-完成)、对应运行产物 |

正式计算源码是 `15d977797e9b2b0024453df67141ffd23d694fbb`，之后的文档提交记录 prepare 和实验完成；“最新 Git 文档提交”不等于“当时运行源码提交”。本手册也不会补造原本没有记录的命令、Top8、随机层集合或耗时。

## 14. 研读练习与修改导航

### 14.1 不运行程序的纸面练习

1. **画一条样本流**：从源行出发，标出 sample_id、prompt、token、mask、labels、micro-batch、loss、预测和评分各自在哪个函数产生。
2. **手算重要性**：两条样本分别为 `(q, qA, qM)=(0.6,0.4,0.65)` 与 `(0.5,0.6,0.4)`。该层分数是 `(0.25+0.20)/2=0.225`；解释为什么不能让变化方向抵消。
3. **追踪一次 hook 异常**：假设 MLP forward 抛错，沿 context manager 的 finally 找到移除 handle 和解除登记的位置。
4. **手算监督错位**：拿第 5 章的 8 列示意，标出三项有效预测是位置 `2→3`、`3→4`、`4→5`。解释为什么位置 5 预测 padding 不计 loss。
5. **手算一次 epoch**：写出 1,250 个 micro-batch 怎样变为 156 组，最后两个为何被 drop；解释 48 样本-次与 16 个样本的区别。
6. **追踪断点恢复**：从 epoch2/cursor0/global156 出发，找到重建对象、安装 RNG、读取下一批和保存下次 checkpoint 的顺序。
7. **纸面评估**：分别解析 `solution1`、`solution1 or solution2`、`solution10`，再解释为什么无效生成仍在分母中。
8. **划证据边界**：从结果表写出三条观测事实、三条尚无证据的因果推测；不要把二者混在结论里。

这些练习是阅读辅助，不要求产生新测试报告、模型前向或远端执行。

### 14.2 想改某部分，应先读哪些位置

下表只说明修改范围，不授权执行新实验。涉及正式结果的关键选择仍须用户确认；冻结配置不能原地改到与旧身份链混用。

| 修改目标 | 至少联读的模块/资料 | 最容易漏的连带约束 |
|---|---|---|
| 换模型、层数或投影结构 | model_loader、trainer、m7_experiment、冻结配置、论文方法与实验设置 | 28/N250/Top8 等固定校验、Q/K/V 形状、base 指纹、输出结构 |
| 改采样或数据 revision | m7_dataset、m7_protocol、prepare_data、现有 audit | 新抽样清单/哈希、训练校准包含关系、直接输入交集、来源许可 |
| 改 prompt 或答案边界 | m7_protocol、m7_tokenization、m7_batches、causal_loss | BPE 前缀、末尾换行、答案隔离、labels shift、重新生成输入身份 |
| 改 batch、顺序或尾组 | m7_batches、m7_training、m7_session、m7_checkpoint | 实际样本使用量、loss reduction、步数、游标算术、drop 清单 |
| 改消融算法 | ablation、calibration、selection、论文 Algorithm 1/公式 (5) | 固定原 token、独立 scope、主输出结构、异常清理；不能悄换为 path patching |
| 改 LoRA 目标、rank 或 alpha | trainer、m7_experiment、checkpoint 身份与配置 | 参数对象白名单、初始化、实际参数量、是否仍能比较 |
| 改生成或答案抽取 | _greedy、evaluate、m7_protocol、论文 Appendix C.3 | 只解析续文、任务合法标签、冲突规则、分母、宏平均可比性 |
| 增加计时或日志 | m7_experiment、m7_session、运行记录 | CUDA 同步边界、session/命令墙钟区别、私有题面与结果不外泄 |
| 增加恢复能力 | m7_checkpoint、m7_session、CLI | fresh 对象、有序参数、RNG 最后、环境边界、不覆盖、汇总目录选择 |

### 14.3 读完后应能口头解释的十句话

- 校准不看参考答案，测的是基础模型自己原始预测 token 的概率变化。
- Attention 与 MLP 是两次独立输出消融，不是同时关掉整个 block。
- 先逐样本取两项绝对差，再跨样本平均，最后 Top-K。
- 选层决定给哪里加 LoRA；未选层仍然参与完整前向。
- Full 是全层 LoRA，不是全参数微调；Full/K8 不同参数预算。
- mask 判断有效位置，不能用 pad token ID 排除真实 EOS。
- labels 屏蔽 prompt，causal loss 只 shift 一次。
- micro-batch、累积组、optimizer step 和 epoch 是四个不同层级。
- 恢复训练需要模型、数据、优化器、scaler、RNG 和游标一致，不只是 adapter 权重。
- 跑完、数值有限和源码无缺陷是不同命题；本次排名与论文不同的主要原因仍未被确认。

**建议的阅读终点**：能从正式 CLI 沿调用链定位一条样本如何进入校准、训练与评分，并能说明每个阶段保存了什么、失败时留下什么、哪些说法仍需证据。到这里即可停下，本手册不自动进入新实验阶段。
