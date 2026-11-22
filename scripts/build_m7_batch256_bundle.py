"""在本地从干净HEAD制作batch256离线交付目录，不连接服务器或运行实验/测试。

调用者负责先完成并授权本地提交；本程序不add/commit/push、不修改Git配置。完整bundle
包含HEAD可达历史，不是工作树压缩：必须使用可信仓库，且不能把含私有数据/凭据的提交
打包。产物只存本地.cache新目录，不自动上传；失败保留部分文件，不覆盖或自动重试。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = '/root/autodl-tmp/adaptive-lora-m7-batch256-20261122-01'
PROFILE = 'configs/m7_batch256_autodl.json'
PROTOCOL = 'configs/qwen2_5_1_5b_commonsense_r16_batch256.json'
DEPLOY_SCRIPT = 'scripts/deploy_m7_batch256.sh'
# 只约束交付所需文件存在，不执行模型、单测或协议预检。实际协议校验仍在正式入口内。
REQUIRED = (
    PROFILE, PROTOCOL, DEPLOY_SCRIPT, 'configs/m7_formal_autodl.json',
    'configs/qwen2_5_1_5b_commonsense_r16.json', 'scripts/run_m7_experiment.py',
    'scripts/m7_batch256.sh', 'src/adaptive_lora/m7_experiment.py',
    'src/adaptive_lora/m7_protocol.py', 'src/adaptive_lora/m7_reuse.py',
    'src/adaptive_lora/m7_run_io.py',
)


def git(*arguments):
    """仅在项目根运行显式Git操作；不经过shell、不读取数据目录内的Python模块。"""
    return subprocess.check_output(['git', '-C', str(ROOT), *arguments])


def sha256(path):
    """流式记录交付文件字节身份；这是传输完整性检查，不是来源签名或测试结论。"""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def refuse_private_paths():
    """拒绝历史中明显的数据/权重/密钥路径；不承诺识别任意文件内的秘密或隐私。

    bundle包含可达历史，因此不能只检查当前树。路径扫描不打印命中内容；大小上限
    另行限制意外大包。调用者仍须负责可信源码和发布审批，本工具永不公开发布。
    """
    records = git('rev-list', '--objects', 'HEAD').decode('utf-8').splitlines()
    private_roots = {'.cache', '.venv', '.claude', '.codex', 'data', 'models', 'results',
                     'checkpoints', 'outputs', 'secrets'}
    private_suffixes = {'.safetensors', '.bin', '.pt', '.pth', '.ckpt', '.gguf', '.parquet',
                        '.arrow', '.jsonl', '.pem', '.key', '.p12', '.pdf'}
    for record in records:
        _, separator, name = record.partition(' ')
        # rev-list可能给根tree附空路径；它没有文件名，不能索引PurePosixPath('').parts。
        # 只跳过无路径对象，其子tree/blob仍由rev-list单独列出并执行相同私有路径筛查。
        if not separator or not name:
            continue
        path = PurePosixPath(name)
        if (path.parts[0] in private_roots or path.suffix.lower() in private_suffixes or
                path.name == '.env' or path.name.startswith('.env.') or
                'credentials' in path.name.lower()):
            raise ValueError('Reachable history contains a private-resource path; do not publish or package it')


def build(output):
    """生成source.bundle、固定SHA、启动器、清单与SHA256SUMS，返回交付摘要。

    只接受.cache内不存在的新目录，拒绝dirty工作树以防遗漏未提交实现。先检查来源，
    最后写完成清单；本地Git不可用或工作未提交时不能声称离线包已经制作完成。
    """
    output = output.resolve()
    cache = (ROOT / '.cache').resolve()
    if output == cache or not output.is_relative_to(cache) or output.exists() or output.is_symlink():
        raise ValueError('Output must be a new directory below the local .cache')
    if git('status', '--porcelain', '--untracked-files=all').strip():
        raise ValueError('Commit intended local changes first; dirty source cannot be released')
    commit = git('rev-parse', 'HEAD').decode('ascii').strip()
    if re.fullmatch(r'[0-9a-f]{40}', commit) is None:
        raise ValueError('Expected a full SHA1 source commit')
    refuse_private_paths()
    contents = {name: git('show', commit + ':' + name) for name in REQUIRED}
    profile = json.loads(contents[PROFILE])
    config = json.loads(contents[PROTOCOL])
    if (profile['work_dir'] != DEPLOY_ROOT + '/work' or profile['protocol_config'] != PROTOCOL or
            profile['checkpoint_every'] != 39 or config['training']['gradient_accumulation'] != 32 or
            config['profile'] != 'm7-commonsense-r16-single-gpu-batch256-v1'):
        raise ValueError('Committed deployment paths or batch256 identity differ')
    for source_name, pinned_key in (('configs/m7_formal_autodl.json', 'profile_sha256'),
                                    ('configs/qwen2_5_1_5b_commonsense_r16.json', 'config_sha256')):
        if hashlib.sha256(contents[source_name]).hexdigest() != profile['reuse_source'][pinned_key]:
            raise ValueError('Committed baseline configuration differs from the pinned source')
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    bundle = output / 'source.bundle'
    git('bundle', 'create', str(bundle), 'HEAD')
    if bundle.stat().st_size > 64 * 1024 * 1024:
        raise ValueError('Bundle exceeds the 64 MiB source-only delivery limit')
    (output / 'source_commit.txt').write_bytes((commit + '\n').encode('ascii'))
    # 从Git blob取LF字节，避免Windows checkout的CRLF影响服务器Bash入口。
    (output / 'deploy_m7_batch256.sh').write_bytes(contents[DEPLOY_SCRIPT])
    files = {name: {'sha256': sha256(output / name), 'bytes': (output / name).stat().st_size}
             for name in ('source.bundle', 'source_commit.txt', 'deploy_m7_batch256.sh')}
    manifest = {'status': 'LOCAL_OFFLINE_BUNDLE_COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'source_commit': commit, 'source_dirty': False, 'deployment_root': DEPLOY_ROOT,
                'profile': PROFILE, 'files': files,
                'required_source_files': {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()},
                'tests_executed': False, 'remote_connected': False, 'gpu_started': False,
                'privacy_scope': 'Path screening only; trusted source and content review remain caller responsibilities'}
    (output / 'release.json').write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    checksums = ''.join(sha256(output / name) + '  ' + name + '\n'
                        for name in (*files, 'release.json'))
    (output / 'SHA256SUMS').write_bytes(checksums.encode('ascii'))
    for path in output.iterdir():
        path.chmod(0o600)
    return {'status': manifest['status'], 'source_commit': commit, 'output': str(output),
            'bundle_bytes': files['source.bundle']['bytes'], 'checksums_sha256': sha256(output / 'SHA256SUMS'),
            'tests_executed': False, 'remote_connected': False, 'gpu_started': False}


def main():
    """显式指定新交付目录；只打印源身份和字节统计，不输出样本或隐私内容。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='必须是.cache下尚不存在的新目录')
    args = parser.parse_args()
    print(json.dumps(build(args.output), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
