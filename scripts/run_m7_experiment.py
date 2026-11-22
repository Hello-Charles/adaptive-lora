"""M7正式入口：prepare/reuse-calibration/summarize不用GPU；模型计算须显式--execute。

batch256在prepare复制已绑定输入，reuse-calibration引用真实N250而不重新前向。无测试、
N1、pilot、下载或安装；失败保留新目录，不重试、不覆盖旧结果或自动启动下一阶段。
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    """先解析启动意图再导入项目；-I下显式使用本仓库src，不落到旧editable安装。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'reuse-calibration', 'calibrate', 'train', 'evaluate', 'summarize'])
    parser.add_argument('--profile', type=Path, default=ROOT / 'configs/m7_formal_autodl.json')
    parser.add_argument('--execute', action='store_true', help='显式启动所选正式GPU阶段；prepare不需要')
    parser.add_argument('--require-batch256', action='store_true',
                        help='要求已有batch256来源profile；不自动切换或改写配置')
    parser.add_argument('--method', choices=['full', 'random_k', 'adaptive_k'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prepared-dir', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--resume', type=Path, help='完整累积组checkpoint；必须另选新output目录')
    parser.add_argument('--training-dir', type=Path, help='评估时使用的完整训练结果目录')
    args = parser.parse_args()
    if args.phase in ('calibrate', 'train', 'evaluate') and not args.execute:
        parser.error('GPU阶段需显式--execute；当前未启动任何实验')
    if args.phase in ('train', 'evaluate') and args.method is None:
        parser.error('train/evaluate必须指定--method')
    if args.resume is not None and (args.phase != 'train' or args.output is None):
        parser.error('--resume仅用于train且须指定新的--output目录')
    os.umask(0o077)
    os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
                       'TOKENIZERS_PARALLELISM': 'false', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
    sys.path.insert(0, str(ROOT / 'src'))
    from adaptive_lora.m7_experiment import (
        load_context, output_path, prepare_data, reuse_calibration, setup_gpu, calibrate, train, evaluate, summarize,
    )
    ctx = load_context(args.profile)
    if args.require_batch256 and 'source' not in ctx:
        parser.error('此入口要求显式batch256来源profile，不接受首轮batch64配置')
    # profile不匹配的校准请求在setup_gpu之前拒绝，避免无意重跑N250或借错旧配置。
    if args.phase == 'calibrate' and 'source' in ctx:
        parser.error('batch256使用reuse-calibration，不执行新的GPU校准')
    if args.phase == 'reuse-calibration' and 'source' not in ctx:
        parser.error('reuse-calibration只用于显式绑定来源的batch256配置')
    output = output_path(ctx, args.output or ctx['work'] / {
        'prepare': 'prepared', 'calibrate': 'calibration', 'reuse-calibration': 'calibration',
        'summarize': 'comparison', 'train': 'train-' + str(args.method),
        'evaluate': 'eval-' + str(args.method)}[args.phase])
    if output.exists() or output.is_symlink():
        parser.error('输出目录已存在；不覆盖，请选择新的--output')
    try:
        if args.phase == 'prepare':
            result = prepare_data(ctx, output)
        elif args.phase == 'reuse-calibration':
            result = reuse_calibration(ctx, output, args.prepared_dir)
        elif args.phase == 'summarize':
            result = summarize(ctx, output)
        else:
            setup_gpu()
            if args.phase == 'calibrate':
                result = calibrate(ctx, output, args.prepared_dir)
            elif args.phase == 'train':
                result = train(ctx, args.method, output, args.prepared_dir, args.selection, args.resume)
            else:
                result = evaluate(ctx, args.method, output, args.prepared_dir, args.selection, args.training_dir)
    except BaseException as error:
        # 只在本阶段已创建的新目录记录失败，不创建假的完成标记或输出原始样本文本。
        if output.is_dir() and not (output / 'failure.json').exists():
            from adaptive_lora.artifacts import write_json
            write_json(output / 'failure.json', {'phase': args.phase, 'exception_type': type(error).__name__,
                       'complete': False, 'automatic_retry': False})
        raise
    print(json.dumps({'phase': args.phase, 'status': result['status'], 'output': str(output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
