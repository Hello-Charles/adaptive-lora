"""M7运行文件的一致编码与只读解析，不加载模型、联网或执行配置内容。

哈希只核对字节/内容身份，不认证作者来源；调用者负责可信存储、权限和生命周期。
严格JSON拒绝重复键与NaN/Infinity扩展常量；参与内容身份编码时进一步拒绝非有限数值。
"""
import hashlib
import json
from pathlib import Path


def require(condition, message):
    """拒绝不一致前提，不自动修复；调用者不得把题面、答案或密钥写进错误文本。"""
    if not condition:
        raise ValueError(message)


def file_sha(path):
    """流式读取文件原始字节并散列，不修改文件；不是语义去重或来源签名。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value):
    """字典排序、列表保序的有限UTF-8 JSON身份；与既有M7编码保持一致。"""
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _pairs(pairs):
    """重复键即失败，不能让后出现的同名字段静默覆盖前值。"""
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    """JSON的NaN/Infinity扩展不属于有效实验元数据。"""
    raise ValueError('Nonfinite JSON constant')


def read_json(path, *, max_bytes=1024 * 1024):
    """只读普通非符号链接JSON，限制字节量；调用者另行核对哈希与父目录来源。

    默认1MiB适用于元数据；私有输入调用者须显式提高上限。不接受可执行反序列化，
    解析过程不会导入文件所在目录的代码，也不隐式建立或覆盖任何文件。
    """
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Expected a regular JSON file')
    with path.open('rb') as handle:
        raw = handle.read(max_bytes + 1)
    require(len(raw) <= max_bytes, 'JSON file exceeds the size limit')
    return json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_constant)
