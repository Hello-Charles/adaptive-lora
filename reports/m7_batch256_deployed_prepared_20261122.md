# M7 batch256 固定源码部署与CPU准备完成（2026-11-22）

面向项目维护者与实验执行者。状态：**BATCH256_DEPLOYED_CPU_PREPARED_GPU_NOT_STARTED**。用户手动上传交付目录后，助手在新机完成校验、固定SHA部署及正式CPU prepare/reuse-calibration；无模型加载、新校准前向或训练。历史权限拒绝不改写为成功，见[此前阻塞记录](m7_migrated_resources_ready_20261122.md)。

## 实际身份与路径

- SSH：`connect.cqa1.seetacloud.com:48898`，复用既有专用密钥，BatchMode与StrictHostKeyChecking始终启用。
- 用户上传目录：`/root/autodl-tmp/m7-batch256-upload-20261122-01`。
- 新部署根：`/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01`。
- 源码：该根下repo，HEAD为 `f3fc5d2297ecb17335d158a09078a42f10205158`，工作树clean，prepared.ok绑定同一SHA。
- 协议文件SHA256：`4e00019d3c419af3fb0099c96269beb4b9886a42fc98ba681587342107e12985`。
- 运行profile文件SHA256：`23b6f74f16708048d8ec3e0571d117b6577fe1a1aff2e3c0cadc360e2c04ef8f`。
- 实现内容SHA256：`ea9e7d1a2d05ea61098991b3a4c1a18754a83fbed0799c63b81acccbdfa04a12`。
- 继续使用 `/root/autodl-tmp/adaptive-lora-m7-20261115-02/venv/bin/python`，未pip安装、下载或升级。
- 环境：Python3.12.3、torch2.6.0+cu124、Transformers5.22.2、PEFT0.21.2、NumPy2.5.4、safetensors0.8.0，与首轮来源记录一致。

文档提交不会替换已部署源码SHA，不将浮动HEAD当作远端执行身份。上传与部署均不包含重新传输模型或私有数据。

## 实际执行与完成事件

在SSH远端依次执行以下操作，整体命令退出0：

```bash
cd /root/autodl-tmp/m7-batch256-upload-20261122-01
printf '%s  SHA256SUMS\n' 0c279daad3ff78bc51d54295518042a8ce6b914c44a224255764799d378e44e4 \
  | sha256sum --check --strict -
sha256sum --check --strict SHA256SUMS
bash /root/autodl-tmp/m7-batch256-upload-20261122-01/deploy_m7_batch256.sh prepare
```

SHA256SUMS自身与预先保存身份匹配；source.bundle、source_commit.txt、deploy_m7_batch256.sh、release.json四项均OK。脚本从本地bundle导入对象并精确检出固定SHA，不访问GitHub，不执行pull。

实际events.tsv（UTC）：

```text
2026-11-22T05:48:41Z  deployment         STARTED
2026-11-22T05:48:41Z  deployment         COMPLETE
2026-11-22T05:48:41Z  prepare-and-reuse  STARTED
2026-11-22T05:48:42Z  prepare-and-reuse  COMPLETE
```

时间戳粒度为秒，不用它推定精确CPU耗时或GPU性能。随后仅用既有解释器 `-I -` 读取新manifest、selection、summary、prepared.ok与Git身份用于报告，不重算重要性、结果或评分。

## 正式CPU准备产物

- `work/prepared/manifest.json`：`DATA_PREPARED_NO_MODEL_EXECUTED`；四个输入/参考文件按首轮原字节复制，无重抽样、渲染或分词。
- 训练10000条，校准250条；八任务评估7500条，七项各1000、openbookqa500。
- 来源快照绑定首轮 **19个文件**，包括输入、真实校准及三方法训练/评估/汇总记录；新m7_reuse来源一致性检查成功。指纹是可信存储中的一致性绑定，不是作者来源签名或独立重评分。
- `work/calibration/summary.json`：`FORMAL_CALIBRATION_REUSED`，本次前向 **0**，来源首轮前向14500；旧selection另存 `source-selection.json`，新selection绑定新prepared。
- `prepared.ok`已写入；`start.requested`不存在，三个新训练目录均不存在。

真实层集合（均零基）：

| 方法 | 实际来源层集合 |
|---|---|
| Full28 | 0–27全部层 |
| Random8（升序） | `[0, 5, 9, 15, 19, 21, 22, 24]` |
| Adaptive8（重要性顺序） | `[0, 27, 16, 1, 15, 21, 18, 11]` |
| Adaptive8（升序） | `[0, 1, 11, 15, 16, 18, 21, 27]` |

这些数组来自已绑定首轮真实产物，不重新抽Random层或运行新校准。

## 已保存训练计划（尚未运行）

micro8、accumulation32、单卡有效batch256；每epoch1250个micro-batch中使用1248个，使用9984条、丢同一批16条。每epoch39次optimizer更新，3epochs共117次；checkpoint_every39，目标39/78/117，最终游标epoch4/next_micro_batch0/global_step117。三方法均须从fresh基础模型、adapter、optimizer/scaler开始，不从旧468步checkpoint续训。

## PASS / FAIL / NOT RUN与边界

- **PASS**：上传文件完整性、固定源码clean部署、正式CPU prepare、正式reuse-calibration、阶段完成身份读取；本轮实际远端命令无失败。
- **NOT RUN（用户要求）**：单测、N1、pilot、独立结果复算、额外数值诊断、GPU恢复对照；上述PASS不是这些测试的替代结论。
- **NOT RUN**：三方法训练、7500条评估及新旧汇总，没有新checkpoint、分数或GPU性能数据。
- 本轮不读取新论文章节，不改变算法、冻结配置或评分规则；论文Section4.5有效64与AppendixC.2四卡256仍未消歧，117是本项目drop算术。
- 上轮盘点的新GPU报告为NVIDIA vGPU-48GB、可见24564 MiB，与旧RTX4090不能认作同硬件，物理SKU与性能等价未证明；后续运行须记录此差异，不把耗时差异纯归因batch。

## 日志与下一步（不自动执行）

远端持久日志：新部署根下 `logs/orchestration.log`、`logs/events.tsv`；私有数据和来源快照仍留授权服务器。会话工具记录保存SSH返回，本报告只导出计数、身份与层号，不复制题面/答案/样本ID。

当前可等待用户明确启动正式GPU实验。已prepare后只能使用以下start形式，**不要再次prepare或用run重建目录**：

```bash
# 尚未执行；须用户明确授权GPU成本及三方法训练/全量评估。
# bash /root/autodl-tmp/m7-batch256-upload-20261122-01/deploy_m7_batch256.sh start --execute
```

正式流程为Full28、Random8、Adaptive8依次各117步训练及各7500条评估，最后汇总。任何阶段失败保留输出并停止，不自动重试、覆盖、降batch、换精度、追加实验或关机。
