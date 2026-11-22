#!/usr/bin/env bash
# 离线交付包的服务器入口：默认仅说明，不联网、不安装、不运行任何测试。
# prepare仅在新目录解出固定Git源码并复用旧输入/真实校准；run/start必须显式--execute。
# 只接受可信本地制作并安全传输的完整包。SHA256核对传输一致性，不是来源签名。
# 不自动后台化、重试、删除失败目录或关闭服务器；调用者负责获批启动和进程托管。
set -Eeuo pipefail
umask 077
ACTION=${1:-info}
case "$ACTION" in
  info)
    printf '%s\n' '离线batch256交付入口（当前不操作服务器/GPU）：' \
      'bash deploy_m7_batch256.sh prepare        # 只做新目录部署 + CPU输入/校准复用' \
      'bash deploy_m7_batch256.sh start --execute # 已prepare后启动正式训练/评估/汇总' \
      'bash deploy_m7_batch256.sh run --execute   # 新目录部署 + CPU准备 + 正式实验，一次执行' \
      '不访问GitHub，不下载/安装，不运行单测、N1、pilot或新GPU校准。'
    exit 0
    ;;
  prepare)
    [[ $# -eq 1 ]] || { printf '%s\n' 'prepare不接受其他参数' >&2; exit 2; }
    ;;
  run|start)
    [[ $# -eq 2 && $2 == --execute ]] || { printf '%s\n' 'GPU入口必须显式--execute' >&2; exit 2; }
    ;;
  *)
    printf '%s\n' '用法：bash deploy_m7_batch256.sh [info|prepare|start --execute|run --execute]' >&2
    exit 2
    ;;
esac
PACKAGE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
DEPLOY_ROOT=/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01
REPO=$DEPLOY_ROOT/repo
PYTHON=/root/autodl-tmp/adaptive-lora-m7-20261115-02/venv/bin/python
# 在创建部署目录前核对完整交付；缺包/旧目录直接停止，不触碰首轮repo/work或环境。
[[ -x "$PYTHON" ]] || { printf '%s\n' '既有解释器不存在；不自动安装' >&2; exit 2; }
command -v git >/dev/null
command -v sha256sum >/dev/null
command -v tee >/dev/null
(cd -- "$PACKAGE" && sha256sum --check --strict SHA256SUMS)
IFS= read -r SOURCE_COMMIT < "$PACKAGE/source_commit.txt"
[[ ${#SOURCE_COMMIT} -eq 40 ]] || { printf '%s\n' '需要完整源码SHA' >&2; exit 2; }
case "$SOURCE_COMMIT" in
  *[!0-9a-f]*|'') printf '%s\n' '源码SHA格式无效' >&2; exit 2 ;;
esac
if [[ "$ACTION" == start ]]; then
  [[ -d "$DEPLOY_ROOT" && ! -L "$DEPLOY_ROOT" && -d "$REPO/.git" && ! -L "$REPO/.git" &&
     -f "$DEPLOY_ROOT/prepared.ok" && ! -L "$DEPLOY_ROOT/prepared.ok" &&
     -d "$DEPLOY_ROOT/logs" && ! -L "$DEPLOY_ROOT/logs" ]] || {
    printf '%s\n' '必须已有本交付包完成的prepare；不自动补跑或修复' >&2; exit 2;
  }
  IFS= read -r PREPARED_COMMIT < "$DEPLOY_ROOT/prepared.ok"
  [[ "$PREPARED_COMMIT" == "$SOURCE_COMMIT" ]] || {
    printf '%s\n' '准备产物的源码身份不同' >&2; exit 2;
  }
else
  [[ ! -e "$DEPLOY_ROOT" && ! -L "$DEPLOY_ROOT" ]] || {
    printf '%s\n' '部署目录已存在；不覆盖、不自动跳过或重试' >&2; exit 2;
  }
  mkdir -- "$DEPLOY_ROOT"
  mkdir -- "$DEPLOY_ROOT/logs"
fi
# 不允许再次启动同一组GPU阶段。失败时保留标记与输出，由调用者显式选择恢复源/新目录。
[[ ! -e "$DEPLOY_ROOT/start.requested" && ! -L "$DEPLOY_ROOT/start.requested" ]] || {
  printf '%s\n' 'GPU流程已请求过；不自动重跑已有实验' >&2; exit 2;
}
exec > >(tee -a "$DEPLOY_ROOT/logs/orchestration.log") 2>&1
PHASE=deployment
mark() {
  # 只追加阶段、UTC时间和状态，不把题面、答案或私有样本身份写入公共日志。
  printf '%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$PHASE" "$1" >> "$DEPLOY_ROOT/logs/events.tsv"
}
failed() {
  # 失败不是成功或可回滚证明；保存退出码后立即退出，不延长、重试或关机。
  local code=$?
  trap - ERR
  mark "FAILED:$code"
  printf '阶段失败：%s，退出码：%s；保留现有产物，不自动重试。\n' "$PHASE" "$code" >&2
  exit "$code"
}
trap failed ERR
if [[ "$ACTION" != start ]]; then
  mark STARTED
  git -c core.hooksPath=/dev/null init --quiet "$REPO"
  git -C "$REPO" config core.autocrlf false
  # 只从交付包导入本地Git对象；不设置网络origin、不执行pull或访问GitHub。
  git -c core.hooksPath=/dev/null -C "$REPO" fetch --no-tags -- "$PACKAGE/source.bundle" HEAD
  git -c core.hooksPath=/dev/null -C "$REPO" checkout --quiet --detach "$SOURCE_COMMIT"
fi
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$SOURCE_COMMIT" &&
   -z "$(git -C "$REPO" status --porcelain)" ]] || {
  printf '%s\n' '部署源码不是固定clean提交' >&2; false;
}
if [[ "$ACTION" != start ]]; then
  mark COMPLETE
fi
export M7_PYTHON="$PYTHON"
export M7_PROFILE="$REPO/configs/m7_batch256_autodl.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
if [[ "$ACTION" != start ]]; then
  PHASE=prepare-and-reuse
  mark STARTED
  bash "$REPO/scripts/m7_batch256.sh" prepare
  (set -o noclobber; printf '%s\n' "$SOURCE_COMMIT" > "$DEPLOY_ROOT/prepared.ok")
  mark COMPLETE
fi
if [[ "$ACTION" == run || "$ACTION" == start ]]; then
  PHASE=formal-experiment
  (set -o noclobber; printf '%s\n' "$SOURCE_COMMIT" > "$DEPLOY_ROOT/start.requested")
  mark STARTED
  bash "$REPO/scripts/m7_batch256.sh" start
  mark COMPLETE
fi
printf '已完成所请求阶段：%s；源码：%s；日志：%s/logs\n' "$ACTION" "$SOURCE_COMMIT" "$DEPLOY_ROOT"
