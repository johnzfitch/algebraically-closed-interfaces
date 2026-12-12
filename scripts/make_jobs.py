"""Write job lists (configs/jobs/<name>.json). A job is {"trainer": "local"|"tinker"|"tinker_pipe", "args": {flag: value}}.

    python scripts/make_jobs.py calib_n1000      # stage 1, first size of the search
    python scripts/make_jobs.py main --n <N per model as model=N ...>
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LOCAL = ['qwen3.5-2b-base', 'gemma-4-e2b', 'smollm3-3b-base']
MICRO = {'gemma-4-e2b': 8, 'smollm3-3b-base': 8}
# Per-model GPU memory cap (train_local --gpu-mem-cap-gb; 0 = no cap). Qwen allocates up to 18.3 GB in training
# (round 1) and hit OOM under the 20 GB default at n2000 from fragmentation (calib_n2000 seeds 901-903,
# 2026-12-09); uncapped, as in round 1, it ran without the sysmem slowdown that the cap exists for (Gemma).
CAP = {'qwen3.5-2b-base': 0}
ARMS = ['U', 'L', 'X', 'P']
CALIB_SEEDS = [901, 902, 903]
MAIN_SEEDS = list(range(8))
SCRATCH_SEEDS = list(range(20))


def local_job(model, arm, seed, phase, n, lr=None):
    a = {'model': model, 'arm': arm, 'coverage': 'k2', 'seed': seed, 'phase': phase, 'n-composed': n}
    if model == 'scratch':
        a.update({'lr': lr if lr is not None else 1e-3, 'epochs': 60})
    if model in MICRO:
        a['micro-batch-size'] = MICRO[model]
    if model in CAP:
        a['gpu-mem-cap-gb'] = CAP[model]
    return {'trainer': 'local', 'args': a}


def tinker_job(arm, seed, phase, n, trainer='tinker'):
    return {'trainer': trainer, 'args': {'model': 'inkling-2-mini', 'arm': arm, 'coverage': 'k2', 'seed': seed,
                                          'phase': phase, 'n-composed': n}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--n', nargs='*', default=[], help='model=N pairs (main) or a single N (calibration)')
    ap.add_argument('--models', nargs='*', default=LOCAL + ['scratch'])
    ap.add_argument('--cap', nargs='*', default=[],
                    help='model=GB overrides of the CAP table for this list (e.g. qwen3.5-2b-base=20.5)')
    ap.add_argument('--seeds', nargs='*', type=int, default=None,
                    help='main lists only: restrict to these seeds (one list per GPU on Runpod, PLAN v5.1)')
    ap.add_argument('--lr', nargs='*', default=[],
                    help='main lists only: model=LR (scratch takes the rate chosen by its calibration sweep)')
    ap.add_argument('--tinker-trainer', choices=['tinker', 'tinker_pipe'], default=None,
                    help='main_inkling only (required there): tinker_pipe if the pipelined trainer passed its check '
                         '(STAGE0.md), else tinker')
    a = ap.parse_args()
    assert a.name != 'main_inkling' or a.tinker_trainer, 'main_inkling needs --tinker-trainer tinker|tinker_pipe'
    lrs = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in a.lr}
    for kv in a.cap:
        m, gb = kv.split('=')
        CAP[m] = float(gb)
    jobs = []
    if a.name.startswith('calib_inkling_n'):
        n = int(a.name[len('calib_inkling_n'):])
        for arm in ARMS:
            for s in CALIB_SEEDS:
                jobs.append(tinker_job(arm, s, f'calib_n{n}', n))
    elif a.name == 'main_inkling':
        n = int(a.n[0])
        for s in MAIN_SEEDS:
            for arm in ARMS:
                jobs.append(tinker_job(arm, s, 'main', n, a.tinker_trainer))
    elif a.name.startswith('calib_scratch_lr'):
        # calib_scratch_lr<lr>_n<N>: PLAN v5 scratch lr sweep; one list and one phase folder per lr, so runs of
        # different lr never share a run folder or a calibrate_select table
        lr_s, n_s = a.name[len('calib_scratch_lr'):].split('_n')
        lr, n = float(lr_s), int(n_s)
        for arm in ARMS:
            for s in CALIB_SEEDS:
                jobs.append(local_job('scratch', arm, s, a.name[len('calib_'):], n, lr=lr))
    elif a.name.startswith('calib_rp_'):
        # calib_rp_<tag>_n<N> --models <model>: PLAN v5.1 fallback, a model's calibration at its chosen size rerun
        # on the Runpod pod when the platform check fails. Own phase folder (calib_rp_n<N>), so pod attempts
        # never sit beside the local calibration attempts of the same seed.
        n = int(a.name.rsplit('_n', 1)[1])
        assert len(a.models) == 1, 'one model per pod calibration list'
        for arm in ARMS:
            for s in CALIB_SEEDS:
                jobs.append(local_job(a.models[0], arm, s, f'calib_rp_n{n}', n))
    elif a.name.startswith('calib_n'):
        # calib_n<N> or calib_n<N>_<tag>: a tagged list re-runs size N (same phase folder, new attempts)
        n = int(a.name[len('calib_n'):].split('_')[0])
        for m in a.models:
            for arm in ARMS:
                for s in CALIB_SEEDS:
                    jobs.append(local_job(m, arm, s, f'calib_n{n}', n))
    elif a.name == 'main' or a.name.startswith('main_') and a.name != 'main_inkling':
        # main or main_<tag> (e.g. main_pretrained, main_scratch): all write to phase folder 'main'
        ns = dict(kv.split('=') for kv in a.n)
        assert 'scratch' not in a.models or 'scratch' in lrs, 'scratch main list needs --lr scratch=<chosen rate>'
        for m in a.models:
            seeds = SCRATCH_SEEDS if m == 'scratch' else MAIN_SEEDS
            if a.seeds is not None:
                assert set(a.seeds) <= set(seeds), 'seeds outside the fixed main seed set'
                seeds = [s for s in seeds if s in a.seeds]
            for s in seeds:
                for arm in ARMS:
                    jobs.append(local_job(m, arm, s, 'main', int(ns[m]), lr=lrs.get(m)))
    else:
        raise SystemExit(f'unknown job list {a.name}')
    out = os.path.join(ROOT, 'configs', 'jobs', f'{a.name}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        old = json.load(open(out, encoding='utf-8'))
        if old != jobs:
            raise SystemExit(f'{out} exists with different jobs; job lists are never rewritten')
    else:
        with open(out + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(jobs, f, indent=1)
        os.replace(out + '.tmp', out)
    print(out, len(jobs), 'jobs')


if __name__ == '__main__':
    main()
