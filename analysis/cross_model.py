"""Cross-model cuts. POST HOC: written 2026-12-12 after the Qwen, Gemma, SmolLM3 and scratch main scores were read.
Nothing here enters PLAN.md's decision rule, which is per model.

    python analysis/cross_model.py <out.json> <name>=<main results dir>,<explore dir> ...

Seed s uses the same world (names, junction graph, held-out pairs, test items) in every model: data/exp1/seed<s>
is shared, and analyze_main checked each run's manifest against it. Training-set size, initialisation and batch
order differ by model. So across the pretrained models the world seed is the unit that repeats.

  A. Pooled contrasts: for each world seed, the mean over the pretrained models of each contrast; then the usual
     seed-level statistics over the 8 world seeds (analyze_main.seed_stats).
  B. Does the world carry the Pair gap? Per arm, Spearman across the 8 world seeds of the Pair error between each
     two models (scratch on its first 8 seeds).
  C. Do the same held-out junction items fail in different models? Per arm and model pair: items failing in both,
     against the number expected if failures were independent within a seed, and how often both wrote the same
     wrong primitive. Failures are held-out junction positions of the depth-3 Pair split (explore tables).
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_main import ARMS, CONTRASTS, seed_stats  # noqa: E402
from explore_load import steps  # noqa: E402

PRE = ['qwen', 'gemma', 'smollm3']


def main():
    out = sys.argv[1]
    spec = dict(a.split('=') for a in sys.argv[2:])
    per, hp = {}, {}
    for name, v in spec.items():
        main_dir, ex_dir = v.split(',')
        rows = [json.loads(l) for l in open(os.path.join(main_dir, 'per_run.jsonl'), encoding='utf-8')]
        per[name] = {(r['arm'], r['seed']): r for r in rows}
        df = steps(ex_dir, final_only=True)
        h = df[(df.split == 'pair') & (df.junction == 1) & (df.seed < 8)].copy()
        h['fail'] = 1 - h.gen_ok_here
        hp[name] = h.set_index(['arm', 'seed', 'k'])[['fail', 'gen_here']].sort_index()
        assert len(hp[name]) == 4 * 8 * 300, (name, len(hp[name]))
    seeds = list(range(8))
    res = {'models': spec, 'A_pooled_over_pretrained': {}, 'B_spearman_pair_error_across_world_seeds': {},
           'C_item_overlap': {}}

    def gap(name, arm):
        return 100 * np.array([per[name][(arm, s)]['iid.exact'] - per[name][(arm, s)]['pair.exact'] for s in seeds])
    print('A. Contrasts pooled over the pretrained models (mean over models per world seed; 8 world seeds)')
    for nm, (hi, lo) in CONTRASTS.items():
        d = np.mean([gap(m, hi) - gap(m, lo) for m in PRE], axis=0)
        st = seed_stats(d)
        res['A_pooled_over_pretrained'][nm] = st
        print(f"   {nm:<28} {st['mean']:+.2f} [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] p={st['signflip_p']:.4f} "
              f"(+{st['n_pos']}/-{st['n_neg']}/0:{st['n_zero']})  per seed {st['per_seed']}")
    print('   Pair gap by arm, mean over the three models then over seeds: ' +
          ', '.join(f"{a} {np.mean([gap(m, a) for m in PRE]):+.2f}" for a in ARMS))

    print('\nB. Pair error (%), per arm and world seed')
    for a in ARMS:
        T = pd.DataFrame({m: [100 * (1 - per[m][(a, s)]['pair.exact']) for s in seeds] for m in spec}, index=seeds)
        rho = T.corr(method='spearman')
        res['B_spearman_pair_error_across_world_seeds'][a] = {
            'pair_error_pct': {m: [round(x, 2) for x in T[m]] for m in spec},
            'spearman': {f'{x}-{y}': float(rho.loc[x, y]) for x, y in itertools.combinations(spec, 2)}}
        print(f'  arm {a}')
        print(T.T.round(1).to_string())
        print('   Spearman across world seeds: ' + ', '.join(f'{x}-{y} {rho.loc[x, y]:+.2f}'
                                                              for x, y in itertools.combinations(spec, 2)))

    print('\nC. Held-out junction failures on the same item in two models (seeds 0-7, 2400 items per arm)')
    for a in ARMS:
        res['C_item_overlap'][a] = {}
        for x, y in itertools.combinations(spec, 2):
            fx, fy = hp[x].loc[a], hp[y].loc[a]
            assert fx.index.equals(fy.index)
            both = (fx.fail == 1) & (fy.fail == 1)
            exp = sum(fx.fail.loc[s].mean() * fy.fail.loc[s].mean() * 300 for s in seeds)
            same = int((both & (fx.gen_here == fy.gen_here)).sum())
            r = {'fail_x': int(fx.fail.sum()), 'fail_y': int(fy.fail.sum()), 'both': int(both.sum()),
                 'expected_if_independent_within_seed': float(exp), 'same_wrong_primitive': same}
            res['C_item_overlap'][a][f'{x}-{y}'] = r
            print(f"  {a} {x}-{y}: fail {r['fail_x']} and {r['fail_y']}; both {r['both']}; expected {exp:.1f}; "
                  f"same wrong primitive {same}")
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)


if __name__ == '__main__':
    main()
