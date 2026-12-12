"""Run folders, provenance, atomic writes, append-only logs and RNG state (AGENTS.md retention rules)."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SECRET_MARKERS = ('api-key', 'api_key', 'apikey', 'token', 'secret')


def now_tag() -> str:
    return _dt.datetime.now().strftime('%Y%m%d-%H%M%S')


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


class JsonlLog:
    """Append-only JSONL log. Opening never truncates; every row is flushed."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, 'a', encoding='utf-8', newline='\n')

    def write(self, row: dict):
        self.f.write(json.dumps(row, separators=(',', ':'), default=_jsonable) + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def make_attempt_dir(run_dir: str) -> str:
    """runs/.../seedK/attempt_<timestamp>[_n]; never reuses an existing attempt folder."""
    os.makedirs(run_dir, exist_ok=True)
    base = os.path.join(run_dir, f'attempt_{now_tag()}')
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = f'{base}_{n}'
    os.makedirs(path)
    return path


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return f'<git failed: {e!r}>'


def project_source_files(exclude_dirs=()) -> list[str]:
    """Every imported module file under the project root (walks sys.modules), excluding output trees."""
    excl = [os.path.abspath(d) for d in exclude_dirs] + [os.path.join(ROOT, 'runs'), os.path.join(ROOT, 'data'),
                                                         os.path.join(ROOT, '.venv')]
    files = set()
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f:
            continue
        f = os.path.abspath(f)
        if f.startswith(ROOT) and not any(f.startswith(e) for e in excl) and os.path.isfile(f):
            files.add(f)
    main = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else None
    if main and main.startswith(ROOT) and os.path.isfile(main):
        files.add(main)
    return sorted(files)


def source_hashes(files=None) -> dict:
    files = files if files is not None else project_source_files()
    return {os.path.relpath(f, ROOT).replace(os.sep, '/'): sha256_file(f) for f in files}


def write_provenance(attempt_dir: str, extra: dict | None = None) -> dict:
    files = project_source_files(exclude_dirs=[attempt_dir])
    src_dir = os.path.join(attempt_dir, 'sources')
    for f in files:
        rel = os.path.relpath(f, ROOT)
        dst = os.path.join(src_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f, dst)
    diff = _git('diff', 'HEAD')
    with open(os.path.join(attempt_dir, 'git_diff.patch'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(diff)
    env = {k: v for k, v in os.environ.items()
           if (k.startswith(('CUDA', 'PYTORCH', 'TORCH', 'CUBLAS', 'NVIDIA', 'HF_', 'TRANSFORMERS', 'OMP', 'MKL',
                             'TOKENIZERS', 'USE_HUB', 'TRITON')) or k == 'CC')
           and not any(s in k.lower() for s in SECRET_MARKERS)}
    prov = {
        'argv': sys.argv, 'cwd': os.getcwd(), 'python': sys.version, 'platform': platform.platform(),
        'hostname': platform.node(), 'git_commit': _git('rev-parse', 'HEAD').strip(),
        'git_status': _git('status', '--short'), 'git_diff_sha256': hashlib.sha256(diff.encode()).hexdigest(),
        'source_sha256': source_hashes(files), 'env': env, 'packages': _packages(), 'gpu': _gpu(),
        'started': _dt.datetime.now().isoformat(),
    }
    if extra:
        prov.update(extra)
    write_json(os.path.join(attempt_dir, 'provenance.json'), prov)
    return prov


def _packages():
    out = {}
    for name in ('torch', 'transformers', 'peft', 'numpy', 'tokenizers', 'safetensors', 'accelerate', 'tinker',
                 'tinker_cookbook', 'tml_renderers', 'huggingface_hub'):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, '__version__', '?')
        except Exception:  # noqa: BLE001
            pass
    return out


def _gpu():
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,'
                                  'utilization.gpu', '--format=csv,noheader'], capture_output=True, text=True,
                                 timeout=30).stdout.strip()
            return {'name': p.name, 'capability': f'{p.major}.{p.minor}', 'total_mem': p.total_memory,
                    'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'nvidia_smi': smi}
    except Exception as e:  # noqa: BLE001
        return {'error': repr(e)}
    return None


def gpu_snapshot() -> str:
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return ''


def rng_state(data_gen=None) -> dict:
    import torch
    st = {'python': random.getstate(), 'numpy_global': np.random.get_state(), 'torch_cpu': torch.get_rng_state()}
    if torch.cuda.is_available():
        st['torch_cuda_all'] = torch.cuda.get_rng_state_all()
    if data_gen is not None:
        st['data_generator'] = data_gen.get_state()
    return st


def set_rng_state(st: dict, data_gen=None):
    import torch
    random.setstate(st['python'])
    np.random.set_state(st['numpy_global'])
    torch.set_rng_state(st['torch_cpu'])
    if 'torch_cuda_all' in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st['torch_cuda_all'])
    if data_gen is not None and 'data_generator' in st:
        data_gen.set_state(st['data_generator'])


def seed_everything(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
