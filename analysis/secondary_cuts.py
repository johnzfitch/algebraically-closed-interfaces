"""Seed-level arm differences on the secondary splits. POST HOC: written 2026-12-12 after the Qwen, Gemma, SmolLM3
and scratch main scores were read. PLAN.md names these splits as secondary but states no contrast for them, so
every number here is exploratory and none enters the decision rule. All four differences are printed for every
split, not a selection.

    python analysis/secondary_cuts.py <out.json> <name>=<main results dir>,<explore dir> ...

  A. Exact-match difference in points, per seed, for pair_d2, atomic_only, depth and depth_pair:
     U - X, U - L, L - X, P - U; mean, t-interval, exact sign-flip p (analyze_main.seed_stats).
  B. Atomic-only split by where the atomic-only primitive sits (first step, or a later step): accuracy by arm, the
     same differences, and the first-error classes of the failures.
     With the atomic-only primitive first, the next step is the first time that primitive is a predecessor. In X
     that step has to name the primitive's own output field; in U and L it does not.
  Pooled rows: mean over the three pretrained models per world seed (the worlds are shared), 8 world seeds.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_main import ARMS, seed_stats  # noqa: E402
from explore_load import items  # noqa: E402

DIFFS = [('U', 'X'), ('U', 'L'), ('L', 'X'), ('P', 'U')]
PRE = ['qwen', 'gemma', 'smollm3']
WIRING = {'wrong_in_field', 'wrong_own_out_field', 'wrong_prev_out_trained_pred', 'wrong_prev_out_own',
          'wrong_prev_out_other', 'wrong_return_field', 'wrong_reference'}


def fm(st):
    return (f"{st['mean']:+6.1f} [{st['ci95'][0]:+6.1f}, {st['ci95'][1]:+6.1f}] p={st['signflip_p']:.3f} "
            f"(+{st['n_pos']}/-{st['n_neg']})")


def main():
    out = sys.argv[1]
    spec = dict(a.split('=') for a in sys.argv[2:])
    res, acc = {}, {}
    for name, v in spec.items():
        main_dir, ex_dir = v.split(',')
        rows = [json.loads(l) for l in open(os.path.join(main_dir, 'per_run.jsonl'), encoding='utf-8')]
        seeds = sorted({r['seed'] for r in rows})
        R = {(r['arm'], r['seed']): r for r in rows}
        A = {sp: {a: 100 * np.array([R[(a, s)][f'{sp}.exact'] for s in seeds]) for a in ARMS}
             for sp in ('pair_d2', 'atomic_only', 'depth', 'depth_pair')}
        it = items(ex_dir)
        it = it[(it.step == it.step.max()) & (it.split == 'atomic_only')].copy()
        it['first'] = it.atomic_pos.map(lambda x: x[0] == 0)
        cls = {}
        for key, sub in (('atomic_only, primitive first', it[it['first']]), ('atomic_only, primitive later', it[~it['first']])):
            t = sub.groupby(['arm', 'seed']).exact.mean().unstack('arm')
            A[key] = {a: 100 * t[a].reindex(seeds).values for a in ARMS}
            cls[key] = {}
            for a in ARMS:
                f = sub[(sub.arm == a) & (~sub.exact)]
                c = Counter((x or {}).get('cls', 'none_recorded') for x in f.first_error)
                cls[key][a] = {'n_items': int((sub.arm == a).sum()), 'n_fail': int(len(f)),
                               'first_error_field_or_wiring': int(sum(v_ for k, v_ in c.items() if k in WIRING)),
                               'first_error_class': dict(c.most_common())}
        acc[name] = A
        res[name] = {'n_seeds': len(seeds), 'splits': {}, 'atomic_only_first_error': cls}
        print(f'\n===== {name} ({len(seeds)} seeds)')
        for sp, by in A.items():
            res[name]['splits'][sp] = {'mean_pct': {a: float(by[a].mean()) for a in ARMS},
                                       'diff': {f'{x}-{y}': seed_stats(by[x] - by[y]) for x, y in DIFFS}}
            print(f'  {sp}: ' + ', '.join(f'{a} {by[a].mean():.1f}' for a in ARMS))
            for x, y in DIFFS:
                print(f"      {x} - {y}: {fm(res[name]['splits'][sp]['diff'][f'{x}-{y}'])}")
        for key in cls:
            print(f'  {key}, failures whose first error is a field or wiring error: ' + ', '.join(
                f"{a} {cls[key][a]['first_error_field_or_wiring']}/{cls[key][a]['n_fail']}" for a in ARMS))
    if all(m in acc for m in PRE):
        res['pooled_pretrained'] = {}
        print('\n===== pooled over the pretrained models (mean over models per world seed; 8 world seeds)')
        for sp in acc[PRE[0]]:
            res['pooled_pretrained'][sp] = {}
            print(f'  {sp}: ' + ', '.join(f"{a} {np.mean([acc[m][sp][a] for m in PRE]):.1f}" for a in ARMS))
            for x, y in DIFFS:
                st = seed_stats(np.mean([acc[m][sp][x] - acc[m][sp][y] for m in PRE], axis=0))
                res['pooled_pretrained'][sp][f'{x}-{y}'] = st
                print(f'      {x} - {y}: {fm(st)}')
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)


if __name__ == '__main__':
    main()
