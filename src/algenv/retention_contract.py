"""Retention contract: what a finished run directory must contain, checked from the files themselves.

Policy (TASKS.md, ~/.claude/skills/experiment-data-retention): collect more than the analysis needs,
never less. A contract lists required artifacts; check() opens each one and returns the violations.

    from retention_contract import check, SMALL_TRAINER
    problems = check(run_dir, SMALL_TRAINER, steps=200, eval_steps=[0, 100, 200])

Contract entries (all optional):
  glob            path pattern relative to the run directory
  min / min_from  minimum match count (an int, or 'evals' = len(eval_steps), 'steps' = steps)
  torch_keys      keys a torch file must contain (dict payload)
  npz_keys        arrays an .npz must contain
  float_min_bits  every floating array in the .npz/.npy must have at least this many bits (32: no
                  float16/bfloat16 copies of values that were computed in float32 or float64)
  jsonl_rows_min  minimum rows ('steps' = one per optimizer step)
  jsonl_keys      keys every row must contain
  step_set        'evals' or 'milestones': the <n> in step_<n> / snap_<n> file names must cover every
                  eval step / every retained-weights step
  torch_dim0_min  {dotted.key: n} tensors in a torch payload whose first dimension must be >= n (an int or
                  'probe_windows'): a probe must hold every requested example, not the first chunk
  jsonl_last_step 'steps' (or an int): a periodic log (diagnostics, evals) must reach the final step, not
                  stop at the last multiple of its interval before it; jsonl_step_keys names the step field(s)
Global keys: forbid_float16 (no float16 array anywhere in the run directory), forbid (globs that must
not exist).
"""
import glob as _glob
import json
import os
import re
import zipfile

import numpy as np


def _npy_dtype(f):
    major, _ = np.lib.format.read_magic(f)
    reader = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
    shape, _, dtype = reader(f)
    return shape, dtype


def array_dtypes(path):
    """{name: (shape, dtype)} for an .npy or .npz, read from headers only."""
    out = {}
    if path.endswith('.npy'):
        with open(path, 'rb') as f:
            out[os.path.basename(path)] = _npy_dtype(f)
    elif path.endswith('.npz'):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                with z.open(n) as f:
                    out[n[:-4] if n.endswith('.npy') else n] = _npy_dtype(f)
    return out


def _resolve(v, steps, eval_steps, milestone_steps=(), probe_windows=None):
    if v == 'evals':
        return len(eval_steps)
    if v == 'milestones':
        return len(milestone_steps)
    if v == 'steps':
        return steps
    if v == 'probe_windows':
        return probe_windows
    return int(v)


def _dotted(obj, key):
    for part in key.split('.'):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def check(run_dir, contract, steps=None, eval_steps=(), milestone_steps=(), probe_windows=None):
    """milestone_steps: steps whose weights the data plan retains; probe_windows: examples per probe."""
    problems = []
    for item in contract.get('files', []):
        pattern = os.path.join(run_dir, item['glob'])
        hits = sorted(_glob.glob(pattern, recursive=True))
        need = _resolve(item.get('min_from', item.get('min', 1)), steps, eval_steps, milestone_steps, probe_windows)
        if len(hits) < need:
            problems.append(f"{item['glob']}: {len(hits)} file(s), need >= {need}")
            continue
        if item.get('step_set'):
            want = eval_steps if item['step_set'] == 'evals' else milestone_steps
            got = {int(m.group(1)) for h in hits for m in [re.search(r'(?:step|snap)_(\d+)', os.path.relpath(h, run_dir))] if m}
            missing = sorted(set(want) - got)
            if missing:
                problems.append(f"{item['glob']}: missing steps {missing[:10]}")
        first = len(problems)
        for h in hits[:64]:
            rel = os.path.relpath(h, run_dir)
            if item.get('torch_keys') or item.get('torch_dim0_min'):
                import torch
                try:
                    obj = torch.load(h, map_location='cpu', weights_only=False)
                except Exception as e:  # noqa: BLE001
                    problems.append(f'{rel}: unreadable ({e!r})')
                    continue
                miss = [k for k in item.get('torch_keys', []) if not (isinstance(obj, dict) and k in obj)]
                if miss:
                    problems.append(f'{rel}: missing keys {miss}')
                for key, n in item.get('torch_dim0_min', {}).items():
                    n = _resolve(n, steps, eval_steps, milestone_steps, probe_windows)
                    t = _dotted(obj, key)
                    if t is None or not hasattr(t, 'shape'):
                        problems.append(f'{rel}: no tensor {key}')
                    elif n and (len(t.shape) == 0 or t.shape[0] < n):
                        problems.append(f'{rel}: {key} holds {tuple(t.shape)[:1]} examples, need >= {n}')
            if item.get('npz_keys') or item.get('float_min_bits'):
                try:
                    arrays = array_dtypes(h)
                except Exception as e:  # noqa: BLE001
                    problems.append(f'{rel}: unreadable ({e!r})')
                    continue
                miss = [k for k in item.get('npz_keys', []) if k not in arrays]
                if miss:
                    problems.append(f'{rel}: missing arrays {miss}')
                bits = item.get('float_min_bits')
                if bits:
                    bad = {k: str(dt) for k, (_, dt) in arrays.items() if dt.kind == 'f' and dt.itemsize * 8 < bits}
                    if bad:
                        problems.append(f'{rel}: floating arrays below {bits} bits: {bad}')
            if item.get('jsonl_rows_min') or item.get('jsonl_keys') or item.get('jsonl_last_step'):
                rows = [json.loads(line) for line in open(h, encoding='utf-8') if line.strip()]
                need_rows = _resolve(item.get('jsonl_rows_min', 0), steps, eval_steps)
                if item.get('jsonl_last_step'):
                    last_need = _resolve(item['jsonl_last_step'], steps, eval_steps)
                    keys_ = item.get('jsonl_step_keys', ['step'])
                    seen = [r[k] for r in rows for k in keys_ if isinstance(r.get(k), (int, float))]
                    if not seen or max(seen) < last_need:
                        problems.append(f'{rel}: last logged step {max(seen) if seen else None}, need {last_need} '
                                        '(periodic measurements must include the final step)')
                if len(rows) < need_rows:
                    problems.append(f'{rel}: {len(rows)} rows, need >= {need_rows}')
                keys = item.get('jsonl_keys', [])
                bad = [i for i, r in enumerate(rows) if any(k not in r for k in keys)]
                if bad:
                    problems.append(f'{rel}: {len(bad)} rows lack one of {keys} (first row {bad[0]})')
        if len(problems) - first > 4:              # same defect in many files: keep three examples and a count
            extra = len(problems) - first - 3
            problems[first + 3:] = [f"{item['glob']}: {extra} more problem(s) of the same kind"]
    for pat in contract.get('forbid', []):
        hits = _glob.glob(os.path.join(run_dir, pat), recursive=True)
        if hits:
            problems.append(f'forbidden {pat}: {[os.path.relpath(h, run_dir) for h in hits[:5]]}')
    if contract.get('forbid_float16'):
        for h in _glob.glob(os.path.join(run_dir, '**', '*.np[yz]'), recursive=True):
            try:
                f16 = [k for k, (_, dt) in array_dtypes(h).items() if str(dt) == 'float16']
            except Exception:
                continue
            if f16:
                problems.append(f'{os.path.relpath(h, run_dir)}: float16 arrays {f16}')
    return problems


# Small CPU-sized trainers (chirality, match3, shiftlen, posmix, match3_lb): the models are kilobytes,
# so every eval point keeps weights, per-example float32 outputs and a fixed-probe dump.
SMALL_TRAINER = {
    'files': [
        {'glob': 'config.json'},
        {'glob': 'provenance.json'},
        {'glob': 'sources/**/*.py', 'min': 2},
        {'glob': 'train_steps.jsonl', 'jsonl_rows_min': 'steps', 'jsonl_keys': ['step', 'loss', 'lr', 'gnorm']},
        {'glob': 'milestones/step_*.pt', 'min_from': 'evals', 'step_set': 'evals'},
        {'glob': 'eval/step_*.npz', 'min_from': 'evals', 'step_set': 'evals', 'float_min_bits': 32},
        {'glob': 'probes/step_*.npz', 'min_from': 'evals', 'step_set': 'evals', 'float_min_bits': 32},
        {'glob': 'final_state.pt', 'torch_keys': ['model', 'opt', 'rng', 'generators', 'step']},
    ],
    'forbid_float16': True,
}

# LM trainers (train_review.py and its relation/R2 callers). Weights are ~0.5 GB, so milestones are
# a schedule rather than every eval; everything else is kept in full.
LM_TRAINER = {
    'files': [
        {'glob': 'config.json'},
        {'glob': 'model.pt'},
        {'glob': 'train.jsonl', 'jsonl_rows_min': 'steps', 'jsonl_keys': ['step', 'loss', 'gnorm', 'lr']},
        {'glob': 'attempts/*/launch.json'},
        {'glob': 'attempts/*/provenance.json'},
        {'glob': 'attempts/*/batch_order.jsonl'},
        {'glob': 'attempts/*/train.jsonl', 'jsonl_rows_min': 'steps'},
        {'glob': 'attempts/*/milestones/snap_*.pt', 'min': 1},
        {'glob': 'attempts/*/final_state.pt', 'torch_keys': ['model', 'opt', 'gen', 'rng', 'step']},
        {'glob': '**/final_val_token_loss*.npy', 'float_min_bits': 32},
        {'glob': 'attempts/*/fixed_probes/step_*/outputs.npz', 'min': 1, 'float_min_bits': 32},
    ],
    'forbid_float16': True,
}

# The full LM data plan (2026-10-27, after the R2 controls audit): per-token evaluation outputs with
# entropy / logsumexp / top-k at every evaluation and at the end, weights at every planned milestone,
# fixed probes at every milestone holding every requested window, and one pre-clip gradient-norm row
# per step. check(..., eval_steps=[...], milestone_steps=[...], probe_windows=16).
EVAL_FIELDS = ['loss', 'target', 'target_logprob', 'logsumexp', 'entropy', 'topk_ids', 'topk_logits', 'window_start']
LM_TRAINER_FULL = {
    'files': LM_TRAINER['files'] + [
        {'glob': 'attempts/*/validation_outputs/step_*.npz', 'min_from': 'evals', 'step_set': 'evals',
         'npz_keys': EVAL_FIELDS, 'float_min_bits': 32},
        {'glob': 'attempts/*/final_validation_outputs.npz', 'npz_keys': EVAL_FIELDS, 'float_min_bits': 32},
        {'glob': 'attempts/*/milestones/snap_*.pt', 'min_from': 'milestones', 'step_set': 'milestones'},
        {'glob': 'attempts/*/fixed_probes/step_*/outputs.npz', 'min_from': 'milestones', 'step_set': 'milestones',
         'float_min_bits': 32},
        {'glob': 'attempts/*/fixed_probes/step_*/layer_*.pt',
         'torch_dim0_min': {'input': 'probe_windows', 'output': 'probe_windows'}},
        {'glob': 'attempts/*/grad_norms.jsonl', 'jsonl_rows_min': 'steps'},
    ],
    'forbid_float16': True,
}

# R2 relation-slot runs: the full LM plan plus training-batch layer diagnostics that reach the final step
# (the fixed-probe layer files carry final-step diagnostics on validation windows; this is the training series).
R2_TRAINER = {
    'files': LM_TRAINER_FULL['files'] + [
        {'glob': 'layer_diagnostics.jsonl', 'jsonl_last_step': 'steps',
         'jsonl_step_keys': ['optimizer_step', 'step_since_launch', 'step']},
    ],
    'forbid_float16': True,
}

# Synthetic relation-slot studies (stage1.py / stage1_r2.py): every model and its per-example outputs.
SYNTHETIC_RUN = {
    'files': [
        {'glob': '**/*.pt', 'min': 1},
        {'glob': '**/*.npz', 'min': 1, 'float_min_bits': 32},
    ],
    'forbid_float16': True,
}
