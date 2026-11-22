#!/usr/bin/env bash
# batch256独立启动器：默认只说明，prepare仅复制来源输入并引用真实N250，不使用GPU。
# start须由用户明确授权；它只做三方法新训练/评估/汇总，不重新calibrate、不安装下载。
# 每阶段新建输出，任一步失败立即停止，不自动重试、跳过已存在目录或覆盖首轮产物。
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${M7_PYTHON:-/root/autodl-tmp/adaptive-lora-m7-20261115-02/venv/bin/python}
PROFILE=${M7_PROFILE:-$ROOT/configs/m7_batch256_autodl.json}
ENTRY=$ROOT/scripts/run_m7_experiment.py
case "${1:-info}" in
  info)
    printf '%s\n' 'M7 batch256入口（当前不启动GPU）：' \
      'bash scripts/m7_batch256.sh prepare  # CPU复制固定输入 + 复用首轮真实N250/层集合' \
      'bash scripts/m7_batch256.sh start    # 明确授权后：三方法各117步 + 7500条评估/汇总' \
      'accumulation32，checkpoint_every39；不运行单测、N1、pilot或新校准。' \
      '现有来源缺失或哈希不一致即停；不从旧468步checkpoint续跑。'
    ;;
  prepare)
    # 两个CPU阶段都保留来源身份，第二步失败时第一步目录保留，不隐式删除或重试。
    "$PYTHON" -I "$ENTRY" prepare --profile "$PROFILE" --require-batch256
    "$PYTHON" -I "$ENTRY" reuse-calibration --profile "$PROFILE" --require-batch256
    ;;
  start)
    # CLI在GPU初始化前约束profile身份；这里只串联正式阶段，不增加独立预检或测试作业。
    for method in full random_k adaptive_k; do
      "$PYTHON" -I "$ENTRY" train --execute --method "$method" --profile "$PROFILE" --require-batch256
      "$PYTHON" -I "$ENTRY" evaluate --execute --method "$method" --profile "$PROFILE" --require-batch256
    done
    "$PYTHON" -I "$ENTRY" summarize --profile "$PROFILE" --require-batch256
    ;;
  *)
    printf '%s\n' '用法：bash scripts/m7_batch256.sh [info|prepare|start]' >&2
    exit 2
    ;;
esac
