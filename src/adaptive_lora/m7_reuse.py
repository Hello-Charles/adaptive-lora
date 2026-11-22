"""batch256受控复用首轮batch64产物，不运行校准、训练或独立结果复算。

只接受显式固定的旧配置/profile/源码身份。输入、概率和已完成结果只读；新目录复制
原始字节并另写新身份，不改写旧哈希。可信来源、存储权限及无并发修改由调用者负责，
内部指纹不构成作者认证。任何旧来源缺失或不一致立即失败，不重抽样、不下载或重试。
"""
from pathlib import Path
import random
import re
import shutil

from adaptive_lora.artifacts import write_json
from adaptive_lora.m7_protocol import BATCH64_PROFILE, BATCH256_PROFILE, training_plan
from adaptive_lora.m7_run_io import canonical_sha, file_sha, read_json, require

METHODS = ('full', 'random_k', 'adaptive_k')
INPUT_FILES = ('train.private.json', 'calibration.private.json',
               'evaluation_inputs.private.json', 'evaluation_references.private.json')


def validate_source_context(ctx):
    """限制为只改累积组的batch64→256对照；配置解析不会访问远端或加载模型。

    除实验profile、累积次数和说明性decisions外，模型、数据、协议、环境候选与训练
    超参须完全相同。work不能写入旧实验根目录，也不接受嵌套来源链。
    """
    source = ctx['source']
    pins = ctx['profile']['reuse_source']
    require(ctx['config']['profile'] == BATCH256_PROFILE and source['config']['profile'] == BATCH64_PROFILE,
            'Reuse requires batch64 to batch256 experiment identities')
    for key, length in (('source_commit', 40), ('implementation_sha256', 64),
                        ('profile_sha256', 64), ('config_sha256', 64)):
        require(isinstance(pins[key], str) and re.fullmatch(r'[0-9a-f]{%d}' % length, pins[key]) is not None,
                'Invalid pinned source identity')
    require(source['profile_sha256'] == pins['profile_sha256'] and
            source['config_sha256'] == pins['config_sha256'], 'Pinned source configuration bytes changed')
    for key in ('schema_version', 'model', 'dataset', 'protocol', 'environment_candidate'):
        require(ctx['config'][key] == source['config'][key], 'Control changed a non-batch configuration field')
    before, after = source['config']['training'], ctx['config']['training']
    require(before['gradient_accumulation'] == 8 and after['gradient_accumulation'] == 32 and
            {k: v for k, v in before.items() if k != 'gradient_accumulation'} ==
            {k: v for k, v in after.items() if k != 'gradient_accumulation'},
            'Control may only change gradient accumulation')
    require(all(row['status'] == 'confirmed' for row in ctx['config']['decisions']),
            'Control decisions are not confirmed')
    for key in ('python', 'snapshot', 'data_root', 'audit_sha256', 'sampling_sha256', 'attention_backend'):
        require(ctx['profile'][key] == source['profile'][key], 'Control runtime or input source changed')
    require(ctx['profile'].get('skip_pretraining_tests') is True, 'Control must not add pretraining tests')
    protect_source_output(ctx, ctx['work'])


def protect_source_output(ctx, output):
    """拒绝新输出与旧实验根、原始数据或模型快照重叠；自定义--output同样受限。

    既禁止写入来源子目录，也禁止把来源祖先作为新输出，避免触及原repo/work及缓存。
    resolve用于识别现存父目录的符号链接；调用者仍须避免其他进程同时替换目录。
    此函数不创建路径，不把原始数据或来源移动到新实验。
    """
    target = Path(output).resolve()
    source = ctx['source']
    roots = (source['work'].parent.resolve(), source['data_root'].resolve(), source['snapshot'].resolve())
    require(all(not target.is_relative_to(root) and not root.is_relative_to(target) for root in roots),
            'Control output overlaps a read-only source resource')


def _source_identity(ctx, value):
    """核对旧文件自己的身份，不拿新配置哈希覆盖旧记录。"""
    source, pins = ctx['source'], ctx['profile']['reuse_source']
    expected = {key: pins[key] for key in ('source_commit', 'implementation_sha256',
                                         'config_sha256', 'profile_sha256')}
    expected.update(protocol_sha256=source['protocol_sha256'],
                    attention_backend=source['profile']['attention_backend'])
    require(all(value.get(key) == expected_value for key, expected_value in expected.items()),
            'Source artifact identity differs from the pinned run')


def load_source(ctx):
    """读取并绑定已完成首轮的数据/选层/训练身份/公开metrics，返回纯JSON来源快照。

    不重新算重要性、不生成预测、不重评分。私有评估参考只校验文件字节，不在生成前
    解析答案。现有完成标记与哈希能核对一致性，但不能独立证明论文实现正确。
    """
    validate_source_context(ctx)
    source = ctx['source']
    root = source['work']
    require(root.is_dir() and not root.is_symlink(), 'Source experiment directory is unavailable')
    tracked = {}

    def track(relative):
        """记录固定相对产物的字节身份，拒绝通过符号链接跳出旧work。"""
        path = root / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
                'Source artifact is missing or outside the experiment')
        tracked[relative] = {'sha256': file_sha(path), 'bytes': path.stat().st_size}
        return path

    def read(relative, *, max_bytes=1024 * 1024):
        """一次读取前后核对字节，避免生成不自洽的来源快照；不执行文件内容。"""
        path = track(relative)
        value = read_json(path, max_bytes=max_bytes)
        require(file_sha(path) == tracked[relative]['sha256'], 'Source artifact changed while reading')
        return value

    manifest = read('prepared/manifest.json')
    _source_identity(ctx, manifest)
    require(manifest['status'] == 'DATA_PREPARED_NO_MODEL_EXECUTED', 'Source inputs are incomplete')
    require(manifest['model_revision'] == source['config']['model']['revision'] and
            manifest['sampling_sha256'] == source['profile']['sampling_sha256'] and
            manifest['audit_file_sha256'] == source['profile']['audit_sha256'], 'Source input identity changed')
    counts = {row['task']: row['sample_count'] for row in source['config']['dataset']['evaluation_files']}
    require(manifest['train_samples'] == 10000 and manifest['calibration_samples'] == 250 and
            manifest['evaluation_samples'] == counts and manifest['optimizer_steps_per_method'] == 468,
            'Source input counts or batch64 plan differ')
    require(set(manifest['files']) == set(INPUT_FILES), 'Unexpected prepared source file set')
    for name in INPUT_FILES:
        track('prepared/' + name)
        require(tracked['prepared/' + name] == manifest['files'][name], 'Source prepared input bytes changed')

    selection = read('calibration/selection.json')
    _source_identity(ctx, selection)
    require(selection['environment'] == manifest['environment'], 'Source calibration environment differs')
    selection_sha = tracked['calibration/selection.json']['sha256']
    require(selection['prepared_manifest_sha256'] == tracked['prepared/manifest.json']['sha256'] and
            selection['model_revision'] == manifest['model_revision'], 'Source selection refers to different inputs')
    ranked = selection['selected_ranked']
    require(selection['n'] == 250 and selection['layer_count'] == 28 and
            isinstance(ranked, list) and len(ranked) == len(set(ranked)) == 8 and
            all(type(index) is int and 0 <= index < 28 for index in ranked), 'Invalid source N250 Top8')
    calibration = read('calibration/calibration.private.json', max_bytes=128 * 1024 * 1024)
    require(tracked['calibration/calibration.private.json']['sha256'] == selection['calibration_file_sha256'],
            'Source calibration bytes changed')
    require(calibration['n'] == 250 and calibration['layer_count'] == 28 and
            len(calibration['samples']) == 250 and calibration['forward_evaluations'] == 14500 and
            calibration['parameter_fingerprint_before'] == calibration['parameter_fingerprint_after'] and
            calibration['parameter_fingerprint_before']['sha256'] == selection['base_fingerprint'] and
            calibration['hooks_restored'] is True and calibration['all_parameters_frozen'] is True and
            calibration['all_gradients_absent'] is True, 'Source calibration is incomplete or inconsistent')
    # 原始JSONL保留为来源字节；不重算概率或把复用描述成新执行了14,500次前向。
    track('calibration/probabilities.private.jsonl')
    calibration_summary = read('calibration/summary.json')
    require(calibration_summary['status'] == 'FORMAL_CALIBRATION_COMPLETE' and
            calibration_summary['selection_sha256'] == selection_sha and
            calibration_summary['selected_ranked'] == ranked and
            calibration_summary['forward_evaluations'] == 14500, 'Source calibration completion marker differs')

    identities, selected, metrics_by_method = {}, {}, {}
    plan = training_plan(source['config'])
    for method in METHODS:
        trained = read('train-' + method + '/result.json')
        _source_identity(ctx, trained)
        identity = read('train-' + method + '/identity.json')
        require(identity == trained['identity'] and trained['status'] == 'FORMAL_TRAINING_COMPLETE' and
                trained['environment'] == manifest['environment'] and
                trained['method'] == method and trained['session']['all_epochs_complete'] is True and
                trained['session']['position'] == plan['final_position'], 'Source training did not complete')
        expected = {'model_revision': manifest['model_revision'], 'base_fingerprint': selection['base_fingerprint'],
                    'protocol_sha256': source['protocol_sha256'], 'sampling_sha256': manifest['sampling_sha256'],
                    'profile_sha256': source['profile_sha256'], 'selection_sha256': selection_sha,
                    'implementation_sha256': ctx['profile']['reuse_source']['implementation_sha256'],
                    'method': method, 'accumulation': 8, 'micro_batch_size': 8, 'epochs': 3,
                    'micro_batches_per_epoch': 1250, 'training_order': 'none', 'final_partial_group': 'drop',
                    'rank': 16, 'alpha': 32, 'attention_backend': ctx['profile']['attention_backend'],
                    'precision': 'base_fp16_adapter_fp32_amp_fp16', 'train_seed': 42}
        require(all(identity.get(k) == v for k, v in expected.items()), 'Source training settings differ')
        # 固定首轮实际记录的层集合；Random的局部RNG只核对来源，不替新实验抽取另一组层。
        if method == 'full':
            expected_layers = list(range(28))
        elif method == 'random_k':
            expected_layers = sorted(random.Random(source['config']['training']['random_layer_seed']).sample(range(28), 8))
        else:
            expected_layers = sorted(ranked)
        require(identity['selected_layer_indices'] == expected_layers, 'Source layer set differs')
        identities[method], selected[method] = identity, expected_layers
        metrics = read('eval-' + method + '/metrics.json')
        _source_identity(ctx, metrics)
        require(metrics['status'] == 'FORMAL_EVALUATION_COMPLETE' and metrics['method'] == method and
                metrics['environment'] == manifest['environment'] and
                metrics['selection_sha256'] == selection_sha and metrics['total_examples'] == 7500 and
                {task: row['total'] for task, row in metrics['task_counts'].items()} == counts,
                'Source evaluation is incomplete or refers to other inputs')
        metrics_by_method[method] = metrics
    require(len({identity['supervised_examples_sha256'] for identity in identities.values()}) == 1 and
            len({identity['order_sha256'] for identity in identities.values()}) == 1,
            'Source methods used different supervised inputs')

    comparison = read('comparison/summary.json')
    _source_identity(ctx, comparison)
    rows = comparison['rows']
    require(comparison['status'] == 'FORMAL_COMPARISON_COMPLETE' and len(rows) == 3 and
            comparison['environment'] == manifest['environment'] and
            {row['method'] for row in rows} == set(METHODS), 'Source comparison is incomplete')
    for row in rows:
        metrics = metrics_by_method[row['method']]
        require(row['optimizer_steps_total'] == 468 and row['macro_accuracy'] == metrics['macro_accuracy'] and
                all(row['accuracy_' + task] == value for task, value in metrics['task_accuracies'].items()),
                'Source comparison differs from stored metrics')
    reuse = {'schema_version': 1, 'kind': 'batch64_to_batch256_reuse', 'source_work': str(root),
             'source_identity': ctx['profile']['reuse_source'], 'source_environment': manifest['environment'],
             'files': tracked, 'selected_layers_by_method': selected,
             'training_identities': identities, 'comparison_rows': rows}
    return {'manifest': manifest, 'selection': selection, 'reuse': reuse}


def copy_bound_file(source, destination, expected):
    """只向不存在的新文件复制字节，复制前后核对长度和哈希，不重序列化私有输入。

    调用者须先隔离新目录；异常保留部分文件而不删除或覆盖，不能当作完成结果。
    """
    source, destination = Path(source), Path(destination)
    require(source.is_file() and not source.is_symlink() and source.stat().st_size == expected['bytes'] and
            file_sha(source) == expected['sha256'], 'Reuse source bytes changed')
    with source.open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    destination.chmod(0o600)
    require(destination.stat().st_size == expected['bytes'] and file_sha(destination) == expected['sha256'],
            'Copied artifact differs from source')


def prepare_inputs(ctx, output, run_identity):
    """在新prepared复制首轮四个输入文件，另写新manifest；不分词、不抽样或加载模型。

    run_identity由执行层记录当前源码/环境。源文件仍保存原配置身份，新manifest明确区分
    原始来源与当前batch256身份；完成标记最后写出。
    """
    protect_source_output(ctx, output)
    bundle = load_source(ctx)
    reuse, source = bundle['reuse'], ctx['source']['work']
    require(run_identity['environment'] == reuse['source_environment'], 'Control environment differs from source')
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), 'Prepared output already exists')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    files = {}
    for name in INPUT_FILES:
        expected = reuse['files']['prepared/' + name]
        copy_bound_file(source / 'prepared' / name, output / name, expected)
        files[name] = dict(expected)
    old = bundle['manifest']
    manifest = {**run_identity, 'status': 'DATA_PREPARED_NO_MODEL_EXECUTED', 'files': files,
                **{key: old[key] for key in ('model_revision', 'sampling_sha256', 'audit_file_sha256',
                                            'train_samples', 'calibration_samples', 'evaluation_samples')},
                **ctx['plan'], 'source_reuse': reuse, 'tests_executed': False, 'formal_training_started': False}
    write_json(output / 'manifest.json', manifest)
    return manifest


def assert_reuse(ctx, manifest):
    """每个正式阶段重新核对已绑定来源，拒绝缺失、被替换或来自其他实验的复用清单。"""
    bundle = load_source(ctx)
    require(manifest.get('source_reuse') == bundle['reuse'], 'Prepared reuse provenance changed')
    require(manifest['files'] == {name: bundle['reuse']['files']['prepared/' + name] for name in INPUT_FILES},
            'Prepared inputs do not match pinned source bytes')
    return bundle


def reuse_calibration(ctx, prepared, manifest, output, run_identity):
    """复制真实N250产物并建立新selection引用，不执行任何模型前向或重要性复算。

    旧selection原字节另存source-selection.json；新的selection绑定新manifest和来源哈希。
    summary明确本次forward=0，源运行forward=14500，避免把复用伪报为新校准。
    """
    protect_source_output(ctx, output)
    bundle = assert_reuse(ctx, manifest)
    reuse, source = bundle['reuse'], ctx['source']['work']
    require(run_identity['environment'] == reuse['source_environment'], 'Control environment differs from source')
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), 'Calibration output already exists')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name in ('calibration.private.json', 'probabilities.private.jsonl'):
        copy_bound_file(source / 'calibration' / name, output / name, reuse['files']['calibration/' + name])
    copy_bound_file(source / 'calibration/selection.json', output / 'source-selection.json',
                    reuse['files']['calibration/selection.json'])
    selection = {**bundle['selection'], **run_identity,
                 'prepared_manifest_sha256': file_sha(Path(prepared) / 'manifest.json'),
                 'source_selection_sha256': reuse['files']['calibration/selection.json']['sha256'],
                 'source_reuse_sha256': canonical_sha(reuse),
                 'selected_layers_by_method': reuse['selected_layers_by_method']}
    write_json(output / 'selection.json', selection)
    summary = {'status': 'FORMAL_CALIBRATION_REUSED', 'n': 250, 'forward_evaluations': 0,
               'source_forward_evaluations': 14500, 'selected_ranked': selection['selected_ranked'],
               'source_selection_sha256': selection['source_selection_sha256'],
               'source_reuse_sha256': selection['source_reuse_sha256'],
               'selection_sha256': file_sha(output / 'selection.json'), 'formal_training_started': False}
    write_json(output / 'summary.json', summary)
    return summary


def compare_batches(ctx, manifest, rows):
    """仅汇总已完成方法的batch64/256差值，不重生成、重评分或作显著性判断。

    分数差用百分点而非相对百分比；成本仅代表各自最后session，恢复作业不能据此
    比较完整训练总成本。来源身份随对照保存，避免把其他seed或层集合混入旧基线。
    """
    reuse = manifest['source_reuse']
    baseline = {row['method']: row for row in reuse['comparison_rows']}
    current = {row['method']: row for row in rows}
    require(len(rows) == 3 and set(current) == set(baseline) == set(METHODS), 'Incomplete batch comparison')
    differences = []
    tasks = [row['task'] for row in ctx['config']['dataset']['evaluation_files']]
    for method in METHODS:
        old, new = baseline[method], current[method]
        require(old['trainable_parameters'] == new['trainable_parameters'] and
                old['optimizer_steps_total'] == 468 and new['optimizer_steps_total'] == 117,
                'Batch comparison changed parameter budget or update plan')
        differences.append({
            'method': method, 'batch64_macro_accuracy': old['macro_accuracy'],
            'batch256_macro_accuracy': new['macro_accuracy'],
            'macro_delta_pp': 100 * (new['macro_accuracy'] - old['macro_accuracy']),
            'batch64_optimizer_steps': old['optimizer_steps_total'],
            'batch256_optimizer_steps': new['optimizer_steps_total'],
            'trainable_parameters': new['trainable_parameters'],
            'batch64_last_session_seconds': old['training_last_session_seconds'],
            'batch256_last_session_seconds': new['training_last_session_seconds'],
            **{'delta_pp_' + task: 100 * (new['accuracy_' + task] - old['accuracy_' + task]) for task in tasks},
        })
    gaps = {}
    for label, reference in (('adaptive_minus_full', 'full'), ('adaptive_minus_random', 'random_k')):
        before = 100 * (baseline['adaptive_k']['macro_accuracy'] - baseline[reference]['macro_accuracy'])
        after = 100 * (current['adaptive_k']['macro_accuracy'] - current[reference]['macro_accuracy'])
        gaps[label] = {'batch64_pp': before, 'batch256_pp': after, 'change_pp': after - before}
    return {'status': 'BATCH_COMPARISON_COMPLETE', 'source_reuse_sha256': canonical_sha(reuse),
            'source_comparison_sha256': reuse['files']['comparison/summary.json']['sha256'],
            'batch64_plan': training_plan(ctx['source']['config']), 'batch256_plan': ctx['plan'],
            'rows': differences, 'method_gaps': gaps,
            'cost_scope': 'Last session only; not cumulative training cost after resume',
            'interpretation': 'Single-seed joint batch/update-frequency contrast; no causal or significance claim'}
