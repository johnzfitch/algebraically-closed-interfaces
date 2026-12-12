"""Shared by launch_gate.py and run_queue.py: job -> command line, run folder, gate signature, source hashes."""
import glob
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
VENV_PY = os.path.join(ROOT, '.venv', 'Scripts', 'python.exe')
WSL_PY = '~/venvs/algenv-tinker/bin/python'
GATE_DIR = os.path.join(ROOT, 'gate', 'records')
# Tinker trainer modules by job 'trainer' value. 'tinker' (train_tinker) ran every Inkling calibration list and keeps
# that meaning; 'tinker_pipe' (train_tinker_pipe, pipelined, PLAN stage 1) is for the Inkling main batch, added
# 2026-12-12 with no queue live.
TINKER_MODULES = {'tinker': 'algenv.train_tinker', 'tinker_pipe': 'algenv.train_tinker_pipe'}
# files every launch depends on even if a trainer does not import them
EXTRA_SOURCES = ['scripts/launch_gate.py', 'scripts/run_queue.py', 'scripts/jobs_common.py', 'scripts/make_data.py',
                 'src/algenv/contracts.py', 'src/algenv/retention_contract.py', 'data/name_pool.json']


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def jobs_sha(jobs):
    return sha256_bytes(json.dumps(jobs, sort_keys=True).encode())


def argv_of(job, overrides=None):
    a = dict(job['args'])
    a.update(overrides or {})
    out = []
    for k, v in a.items():
        if k == 'model' and job['trainer'] in TINKER_MODULES:
            continue
        if isinstance(v, (list, tuple)):
            out += [f'--{k}'] + [str(x) for x in v]
        else:
            out += [f'--{k}', str(v)]
    return out


def command(job, overrides=None):
    if job['trainer'] == 'local':
        return [VENV_PY, '-m', 'algenv.train_local'] + argv_of(job, overrides)
    if job['trainer'] in TINKER_MODULES:
        inner = 'cd /mnt/r/algebra-env && PYTHONPATH=/mnt/r/algebra-env/src ' + WSL_PY + ' -m ' + \
                TINKER_MODULES[job['trainer']] + ' ' + ' '.join(argv_of(job, overrides))
        return ['wsl', '-e', 'bash', '-lc', inner]
    raise ValueError(job['trainer'])


def run_dir(job, phase=None):
    a = job['args']
    model = a.get('model', 'inkling-2-mini') if job['trainer'] == 'local' else 'inkling-2-mini'
    return os.path.join(ROOT, 'runs', a.get('study', 'exp1'), phase or a['phase'], model, a['coverage'], a['arm'],
                        f'seed{a["seed"]}')


def attempts(rd):
    return sorted(glob.glob(os.path.join(rd, 'attempt_*')))


def finished_attempt(rd):
    done = [a for a in attempts(rd) if os.path.exists(os.path.join(a, 'done.json'))]
    return done[-1] if done else None


def signature(job):
    """Jobs that differ only in seed or phase exercise the same code path and flags."""
    a = {k: v for k, v in job['args'].items() if k not in ('seed', 'phase')}
    return json.dumps({'trainer': job['trainer'], 'args': a}, sort_keys=True)


def current_hashes(rel_paths):
    out = {}
    for r in rel_paths:
        p = os.path.join(ROOT, r)
        out[r] = sha256_file(p) if os.path.exists(p) else None
    return out


def run_logged(cmd, log_path):
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write('$ ' + ' '.join(cmd) + '\n')
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    return p.returncode
