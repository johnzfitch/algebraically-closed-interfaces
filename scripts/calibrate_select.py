"""Stage-1 gate decision for one calibration size (PLAN v5). Reads only, from each run's final eval:
atomic accuracy on the 27 composed primitives (atomic.jsonl rows with no atomic-only step), IID accuracy, and the
atomic-only gate (all 9 depth-1 items of the atomic-only primitives correct). Pair, depth and atomic-only splits
are never opened.

    python scripts/calibrate_select.py configs/jobs/calib_n1000.json

Writes calib/decision_<jobs-name>_<timestamp>.json and prints per model: pass/fail and the numbers behind it.
"""
import datetime
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402

MEAN_MIN, SEED_MIN = 0.975, 0.96


def final_rows(att, split):
    cfg = json.load(open(os.path.join(att, 'config.json'), encoding='utf-8'))
    step = cfg['stop_at']
    p = os.path.join(att, 'eval', f'step_{step:06d}', f'{split}.jsonl')
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def main():
    jobs_path = sys.argv[1]
    jobs = json.load(open(jobs_path, encoding='utf-8'))
    per = defaultdict(lambda: defaultdict(dict))      # model -> arm -> seed -> numbers
    missing = []
    for j in jobs:
        a = j['args']
        att = finished_attempt(run_dir(j))
        if att is None:
            missing.append(run_dir(j))
            continue
        atom = final_rows(att, 'atomic')
        comp = [r for r in atom if not r['atomic_pos']]
        aonly = [r for r in atom if r['atomic_pos']]
        iid = final_rows(att, 'iid')
        per[a['model']][a['arm']][a['seed']] = {
            'atomic_composed': sum(r['exact'] for r in comp) / len(comp),
            'iid': sum(r['exact'] for r in iid) / len(iid),
            'atomic_only_all_correct': all(r['exact'] for r in aonly), 'n_atomic_only_items': len(aonly),
            'attempt': os.path.relpath(att, ROOT)}
    out = {'jobs': jobs_path, 'thresholds': {'mean_min': MEAN_MIN, 'seed_min': SEED_MIN}, 'missing': missing,
           'models': {}}
    for m, arms in per.items():
        ok, why = True, []
        for arm, seeds in sorted(arms.items()):
            for metric in ('atomic_composed', 'iid'):
                vals = [v[metric] for v in seeds.values()]
                mean = sum(vals) / len(vals)
                if mean < MEAN_MIN:
                    ok = False
                    why.append(f'{arm} {metric} mean {mean:.3f}')
                if min(vals) < SEED_MIN:
                    ok = False
                    why.append(f'{arm} {metric} min seed {min(vals):.3f}')
            bad = [s for s, v in seeds.items() if not v['atomic_only_all_correct']]
            if bad:
                why.append(f'{arm} atomic-only gate failed on seeds {bad} (governs the atomic-only split only)')
        out['models'][m] = {'passes_main_gate': ok and not missing, 'reasons': why, 'runs': arms}
        print(m, 'PASS' if ok else 'FAIL', '; '.join(why))
    if missing:
        print('missing runs:', len(missing))
    os.makedirs(os.path.join(ROOT, 'calib'), exist_ok=True)
    tag = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    name = os.path.splitext(os.path.basename(jobs_path))[0]
    p = os.path.join(ROOT, 'calib', f'decision_{name}_{tag}.json')
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=str)
    os.replace(p + '.tmp', p)
    print(p)


if __name__ == '__main__':
    main()
