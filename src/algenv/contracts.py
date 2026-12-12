"""Retention contracts for experiment-1 run folders (AGENTS.md; PLAN.md "Data kept").

check_attempt(attempt_dir) reads the attempt's config.json for steps, eval steps, splits and probe size, applies
the generic checker (retention_contract.check) and the project-specific checks below, and returns problems.

Data plan (what each run keeps; nothing is dropped):
  every optimizer step: loss, pre-clip grad norm (+ per-module-group norms locally), lr, batch item ids,
      target tokens, timing, peak GPU memory (local) / Tinker metrics (Tinker)
  every eval point (step 0, each scheduled eval, the final step): weights (LoRA adapter float32, full model for
      scratch), per-token teacher-forced arrays (float32) and per-item greedy outputs + scoring on every split
  end: optimizer, scheduler, data-order generator and all RNG states (local); Tinker: pointer to the service-side
      training state (optimizer state cannot be downloaded) plus data order and RNG
  end, local only: hidden states of every layer at name-start positions for the fixed probe set (2 x probe_per_split
      items). Intermediate-step probes are regenerable from the kept adapters and the probe set; not stored.
  provenance: argv, git commit + diff, copies of every imported project source, packages, GPU, env, data hashes
"""
from __future__ import annotations

import glob
import json
import os
import struct

from .retention_contract import array_dtypes, check

EVAL_NPZ_LOCAL = ['target_ids', 'word_index', 'target_logprob', 'logsumexp', 'entropy', 'argmax_ids', 'topk_ids',
                  'topk_logprobs', 'item_index', 'item_offsets', 'exact_tf', 'gen_ids', 'gen_offsets',
                  'gen_was_generated']
EVAL_NPZ_TINKER = [k for k in EVAL_NPZ_LOCAL if k not in ('logsumexp', 'entropy')]
STEP_KEYS_COMMON = ['step', 'epoch', 'loss', 'n_target_tokens', 'tokens_seen', 'lr', 'grad_norm', 'batch_items',
                    'step_time', 'wall']
STEP_KEYS_LOCAL = STEP_KEYS_COMMON + ['grad_norm_groups', 'gpu_peak_gb', 'n_micro']
STEP_KEYS_TINKER = STEP_KEYS_COMMON + ['tinker_metrics', 'optim_metrics']
EVAL_ROW_KEYS = ['id', 'exact', 'exact_tf', 'exact_ids', 'gen_text', 'first_error', 'errors', 'exec_outputs',
                 'exec_match', 'heldout_pos', 'atomic_pos']


def _base_files(splits, npz_keys, step_keys):
    files = [
        {'glob': 'config.json'}, {'glob': 'provenance.json'}, {'glob': 'data_manifest.json'},
        {'glob': 'git_diff.patch'}, {'glob': 'console.log'}, {'glob': 'done.json'},
        {'glob': 'sources/**/*.py', 'min': 5},
        {'glob': 'train_steps.jsonl', 'jsonl_rows_min': 'steps', 'jsonl_keys': step_keys, 'jsonl_last_step': 'steps'},
        {'glob': 'eval_summary.jsonl', 'jsonl_keys': ['step', 'split', 'n', 'exact', 'exact_tf', 'exec_match'],
         'jsonl_last_step': 'steps'},
    ]
    for s in splits:
        files.append({'glob': f'eval/step_*/{s}.npz', 'min_from': 'evals', 'step_set': 'evals',
                      'npz_keys': npz_keys, 'float_min_bits': 32})
        files.append({'glob': f'eval/step_*/{s}.jsonl', 'min_from': 'evals', 'step_set': 'evals',
                      'jsonl_keys': EVAL_ROW_KEYS})
    return files


def contract_for(cfg):
    splits = cfg['splits']
    if cfg.get('model') == 'inkling-2-mini':
        files = _base_files(splits, EVAL_NPZ_TINKER, STEP_KEYS_TINKER) + [
            {'glob': 'adapters/step_*/adapter_model.safetensors', 'min_from': 'evals', 'step_set': 'evals'},
            {'glob': 'tinker_checkpoints.jsonl', 'jsonl_keys': ['step', 'path']},
            {'glob': 'final_state.pt', 'torch_keys': ['tinker_state_path', 'rng', 'step', 'order', 'tokens_seen']},
        ]
    else:
        weights = 'adapters/step_*/model.pt' if cfg.get('model') == 'scratch' else \
            'adapters/step_*/adapter_model.safetensors'
        files = _base_files(splits, EVAL_NPZ_LOCAL, STEP_KEYS_LOCAL) + [
            {'glob': weights, 'min_from': 'evals', 'step_set': 'evals'},
            {'glob': 'final_state.pt', 'torch_keys': ['optimizer', 'scheduler', 'rng', 'step', 'order',
                                                      'tokens_seen']},
            {'glob': 'probes/final.npz', 'npz_keys': ['hidden', 'offsets', 'word_index', 'ids'],
             'float_min_bits': 32},
        ]
    return {'files': files, 'forbid_float16': True, 'forbid': ['**/*.tmp', '**/*.tmp.npz', 'adapters/*.download']}


def _safetensors_dtypes(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        head = json.loads(f.read(n))
    return {v['dtype'] for k, v in head.items() if k != '__metadata__'}


def check_attempt(att):
    cfg = json.load(open(os.path.join(att, 'config.json'), encoding='utf-8'))
    steps = cfg['stop_at']
    evals = cfg['eval_steps']
    problems = check(att, contract_for(cfg), steps=steps, eval_steps=evals)
    # every split at every eval step in the summary
    try:
        rows = [json.loads(l) for l in open(os.path.join(att, 'eval_summary.jsonl'), encoding='utf-8')]
        have = {(r['step'], r['split']) for r in rows}
        miss = [(s, sp) for s in evals for sp in cfg['splits'] if (s, sp) not in have]
        if miss:
            problems.append(f'eval_summary.jsonl: missing (step, split) {miss[:6]}')
    except FileNotFoundError:
        pass
    # per-item eval rows: one per test item
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data',
                            cfg['study'], f'seed{cfg["seed"]}', cfg['coverage'])
    for sp in cfg['splits']:
        tp = os.path.join(data_dir, f'test_{sp}.jsonl')
        if not os.path.exists(tp):
            continue
        n_items = sum(1 for l in open(tp, encoding='utf-8') if l.strip())
        for f in glob.glob(os.path.join(att, 'eval', 'step_*', f'{sp}.jsonl')):
            n = sum(1 for l in open(f, encoding='utf-8') if l.strip())
            if n != n_items:
                problems.append(f'{os.path.relpath(f, att)}: {n} rows, {n_items} test items')
    # adapters stored in float32
    for f in glob.glob(os.path.join(att, 'adapters', 'step_*', 'adapter_model.safetensors')):
        dts = _safetensors_dtypes(f)
        if dts - {'F32', 'F64'}:
            problems.append(f'{os.path.relpath(f, att)}: adapter dtypes {sorted(dts)} (need float32)')
    # probe holds every requested item
    pf = os.path.join(att, 'probes', 'final.npz')
    if os.path.exists(pf) and cfg.get('probe_per_split'):
        n = array_dtypes(pf)['ids'][0][0]
        want = 2 * cfg['probe_per_split']
        if n < want:
            problems.append(f'probes/final.npz: {n} items, need {want}')
    # train rows: one per step, consecutive
    tsf = os.path.join(att, 'train_steps.jsonl')
    if os.path.exists(tsf):
        st = [json.loads(l)['step'] for l in open(tsf, encoding='utf-8') if l.strip()]
        if st != list(range(1, steps + 1)):
            problems.append(f'train_steps.jsonl: steps not 1..{steps} exactly once')
    return problems
