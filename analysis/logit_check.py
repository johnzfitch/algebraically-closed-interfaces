"""Log-odds check of the four contrasts, from the per_run.jsonl files of analyze_main.py.

    python analysis/logit_check.py <out.json> <main results dir> [<main results dir> ...]

Written 2026-12-12 AFTER the Qwen, Gemma, SmolLM3 and scratch main scores were read; it does not enter the
decision rule. It stands in for the question PLAN.md put to the mixed logistic model (which could not be fitted
on this data, see mixed_logit.py): a difference in percentage points near the ceiling can change direction on
the log-odds scale, so do the contrasts keep their sign there?

Per run: empirical logit of IID and of Pair exact match with the 0.5 correction, log((k + 0.5) / (n - k + 0.5)),
n = 300; logit gap = logit(IID) - logit(Pair). Per seed: the same four differences of gaps as in the main
analysis. Across seeds: mean, t-interval and exact sign-flip p (analyze_main.seed_stats).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_main import ARMS, CONTRASTS, seed_stats  # noqa: E402


def elogit(frac, n=300):
    k = np.round(np.asarray(frac) * n)
    assert np.allclose(k, np.asarray(frac) * n, atol=1e-6)
    return np.log((k + 0.5) / (n - k + 0.5))


def main():
    out = sys.argv[1]
    res = {}
    for d in sys.argv[2:]:
        rows = [json.loads(l) for l in open(os.path.join(d, 'per_run.jsonl'), encoding='utf-8')]
        model = rows[0]['model']
        seeds = sorted({r['seed'] for r in rows})
        R = {(r['arm'], r['seed']): r for r in rows}
        gap = {a: elogit([R[(a, s)]['iid.exact'] for s in seeds]) - elogit([R[(a, s)]['pair.exact'] for s in seeds])
               for a in ARMS}
        res[model] = {'dir': d, 'n_seeds': len(seeds), 'logit_gap': {a: seed_stats(gap[a]) for a in ARMS},
                      'contrasts': {nm: seed_stats(gap[hi] - gap[lo]) for nm, (hi, lo) in CONTRASTS.items()}}
        print(f'\n== {model} ({len(seeds)} seeds): logit gap by arm ' +
              ', '.join(f"{a} {res[model]['logit_gap'][a]['mean']:+.2f}" for a in ARMS))
        for nm in CONTRASTS:
            st = res[model]['contrasts'][nm]
            print(f"   {nm:<28} {st['mean']:+.2f} [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] p={st['signflip_p']:.4f} "
                  f"(+{st['n_pos']}/-{st['n_neg']}/0:{st['n_zero']})")
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)


if __name__ == '__main__':
    main()
