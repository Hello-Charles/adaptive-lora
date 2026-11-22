# M7 batch256 正式训练与全量评估结果（2026-11-22）

面向项目维护者与实验执行者。用户于2026-11-22明确指令：**“启动正式训练和全量评估”**。当前状态：**FORMAL_BATCH256_CONTROL_COMPLETE**（作业退出码0，七阶段标记齐全）。本文报告本次实际运行的观测值，不是M8完整复现报告，也不构成论文效果复现或因果结论。

CPU准备与来源绑定见[部署准备记录](m7_batch256_deployed_prepared_20261122.md)。

## 执行身份与时间线

| 项目 | 实际值 |
|---|---|
| 固定源码 | `f3fc5d2297ecb17335d158a09078a42f10205158`（repo clean） |
| 启动UTC | `2026-11-22T06:02:05Z`（formal-experiment STARTED） |
| 退出UTC | `2026-11-22T08:23:57Z` |
| 总墙钟 | 约8,512秒（2小时21分52秒，含三方法训练、评估与汇总） |
| 退出码 | **0** |
| 阶段标记 | deploy、prepare-and-reuse、train×3、evaluate×3、comparison 全部COMPLETE |
| 错误信号 | **0**（全文扫描无Traceback、OOM、非有限值） |
| GPU | `NVIDIA vGPU-48GB`，可见24,564 MiB，驱动580.76.05；结束后占用0 MiB |
| 环境 | Python3.12.3、torch2.6.0+cu124、Transformers5.22.2、PEFT0.21.2 |

未运行单测、N1、pilot、独立复算、数值诊断或GPU恢复对照；未重新校准（本次校准前向0）、未重新抽样、未下载或安装、未改动prompt/loss/backend/评分。

## 三方法结果（8任务等权宏平均，7,500条）

| 方法 | batch256宏平均 | 可训元素 | optimizer步数 | 训练session秒数 | peak allocated |
|---|---:|---:|---:|---:|---:|
| Full28 | **69.1125%** | 2,981,888 | 117 | 783.87 | 19,452,172,800 B（约18.12 GiB） |
| Random8 | 65.55% | 851,968 | 117 | 697.92 | 18,710,592,000 B（约17.43 GiB） |
| Adaptive8 | 65.75% | 851,968 | 117 | 697.99 | 18,710,592,000 B（约17.43 GiB） |

逐任务accuracy：

| 方法 | boolq | piqa | siqa | hella | wino | ARC-E | ARC-C | obqa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full28 | 0.657 | 0.768 | 0.662 | 0.729 | 0.528 | 0.859 | 0.664 | 0.662 |
| Random8 | 0.623 | 0.754 | 0.636 | 0.630 | 0.527 | 0.834 | 0.636 | 0.604 |
| Adaptive8 | 0.633 | 0.749 | 0.640 | 0.634 | 0.512 | 0.833 | 0.627 | 0.632 |

Full28与两个K8方法不是同参数预算：Full约为K8的3.5倍（2,981,888 / 851,968）。

## 与batch64首轮的对照

batch64为2026-11-16、源码15d9777、单RTX4090；batch256为本次、源码f3fc5d2、vGPU-48GB实例。

| 方法 | batch64 | batch256 | 宏平均差值 |
|---|---:|---:|---:|
| Full28 | 73.03% | 69.1125% | **−3.9125 pp** |
| Random8 | 70.14% | 65.55% | **−4.5875 pp** |
| Adaptive8 | 69.95% | 65.75% | **−4.20 pp** |

逐任务差值（百分点，batch256 − batch64，取自流水线`delta_pp_*`字段）：

| 方法 | boolq | piqa | siqa | hella | wino | ARC-E | ARC-C | obqa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full28 | +2.90 | −1.70 | −3.20 | −8.80 | −9.40 | −0.60 | −4.10 | −6.40 |
| Random8 | −0.20 | −0.30 | −3.60 | −14.50 | −4.10 | −3.30 | −4.70 | −6.00 |
| Adaptive8 | +3.00 | −2.70 | −3.00 | −14.90 | −4.90 | −1.80 | −4.90 | −4.40 |

方法间差距（由两组宏平均计算，非直接读取`method_gaps`字段）：

| 对比 | batch64 | batch256 | 变化 |
|---|---:|---:|---:|
| Adaptive − Full | −3.08 pp | −3.3625 pp | −0.2825 pp |
| Adaptive − Random | −0.19 pp | +0.20 pp | +0.39 pp |

## 关键观察与解释边界

1. **三种方法在batch256下均低于batch64**，降幅3.9–4.6 pp，方向一致。但这不证明batch是原因：本对照在固定3 epochs下同时改变batch大小与optimizer更新次数（468→117），且两次运行硬件不同（RTX4090 vs vGPU-48GB），ingle seed，**未做因果隔离**。
2. **降幅集中在hellaswag与winogrande**（Full −8.8/−9.4；Random −14.5/−4.1；Adaptive −14.9/−4.9），ARC-Easy与piqa接近持平，boolq在Full与Adaptive上反而上升。是否与任务长度、生成式评分或更新次数有关，当前没有证据，不下结论。
3. **Adaptive与Random在batch256下几乎持平**（65.75 vs 65.55，+0.20 pp），而batch64下Adaptive略低于Random（−0.19 pp）。差距仅0.2 pp量级、单seed、单层集合，**不能称为方法优劣或排序改变**。两种设置下Adaptive均低于Full，与论文主表Adaptive优于Full的排序不一致；原因未确认。
4. **更新次数减少未带来时间收益**：117步与首轮468步的训练session秒数几乎相同（783.87 vs 777.09；697.92 vs 691.86；697.99 vs 691.51）。前向/反向的样本总量不变（每epoch 9,984条、3 epochs），减少的只是optimizer更新次数，因此耗时未被削减。**不能表述为“训练快四倍”**。
5. **显存略高**：Full allocated 18.12 GiB（首轮记录18.6 GB）、K8 17.43 GiB（首轮17.9 GB）；reserved约22.4–22.8 GiB，接近本实例可见24,564 MiB，余量较小，本次未OOM。
6. **两轮均未复现论文数值**（论文参考：Full 56.9%、Adaptive 59.1%，其自身设置），本项目与作者在数据、模板、评分、硬件和实现细节上并非逐项一致，不能横向比较。
7. 训练首步loss三方法相同（2.140133649110794），与同一seed、同一基础模型、同一首批样本一致；末步loss分别为0.10235、0.11024、0.10854。Full28每次记录步的168个梯度张量均非零且有限，AMP启用、scaler scale 65536未回退。
8. 每个方法均保存39/78/117三个完整组checkpoint；可训元素与首轮一致，说明LoRA白名单与冻结基础模型未变。

## 产物与完成判定

上传目录 `/root/autodl-tmp/m7-batch256-upload-20261122-01/`：`launch-01.log`、`launch-01.pid`、`launch-01.exit`（内容为0）。

部署根 `/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01/`：

- `logs/orchestration.log`、`logs/events.tsv`
- `work/train-{full,random_k,adaptive_k}/`：steps.jsonl、39/78/117 checkpoint、identity.json、result.json、summary.json
- `work/eval-{full,random_k,adaptive_k}/`：predictions.private.jsonl、scores.private.json、metrics.json
- `work/comparison/`：`summary.json`、`comparison.csv`、`batch_comparison.json`、`batch_comparison.csv`，状态`FORMAL_COMPARISON_COMPLETE`

`summary.json`确认effective_batch_size=256、gradient_accumulation=32、每epoch使用9,984条/丢弃16条、optimizer_steps_total=117。原始私有预测、题面与答案留服务器，不复制到本地或公开上传；GitHub文档不是这些私有产物的备份。

## 状态

- **PASS**：三方法各117步训练、各7,500条评估、comparison汇总，退出码0，无错误信号。
- **NOT RUN（用户要求）**：单测、N1、pilot、独立结果复算、额外数值诊断、GPU恢复对照。
- 不追加seed、任务或新实验；不因结果不符预期调整评分。如需判断稳定性或因果，应由用户另行决定并承担新成本。
