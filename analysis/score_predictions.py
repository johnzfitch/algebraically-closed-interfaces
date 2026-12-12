"""Scores PREDICTIONS_from_qwen.md (P1-P9) for ONE model, from files already written by the other scripts.

    python analysis/score_predictions.py configs/jobs/<list>.json analysis/results/<main dir>/summary.json \
        analysis/results/<explore dir> <out.json>

Written 2026-12-12 before any Gemma, SmolLM3 or scratch main score was read. Each prediction is pinned to the
quantity that produced Qwen's number in explore_qwen_20261211/FINDINGS.md (the lines are copied from
explore_cuts.py), and the script was first run on Qwen, where every prediction has to come out "agrees".

Readings fixed here, before the other models were opened:
  - "k of 8 seeds" scales to ceil(k/8 * n_seeds) (scratch, 20 seeds: 18 and 15, as PREDICTIONS states).
  - P3, P4: "failures" are held-out junction positions of the depth-3 Pair split where the generated primitive
    is wrong (explore_cuts section 3, `hp`), and "writes a trained successor" is `emit_succ` there. This is not
    analyze_main's `n_fail_trained_successor_at_junction`, which also requires the previous step to be right.
  - P4: seeds where one of the two overlap bins is empty are not counted on either side.
  - P5: strict inequality of the per-seed median margins.
  - P6: the layer is round(0.75 * last layer index); accuracy is pooled over seeds, weighted by the number of
    failed held-out positions. Scored only for arms with at least 50 such positions.
  - P9: Spearman over seeds, loss averaged over steps (steps_per_epoch/2, steps_per_epoch] of the first epoch;
    an undefined correlation (no variation) does not count as positive.
  - A prediction whose condition applies to no arm (no arm reaches the failure count) is "not testable".
"""
import glob
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
from explore_cuts import FAM, STOP  # noqa: E402
from explore_load import ARMS, items, steps  # noqa: E402
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402


def main():
    jobs = json.load(open(sys.argv[1], encoding='utf-8'))
    summ = json.load(open(sys.argv[2], encoding='utf-8'))
    D, out = sys.argv[3], sys.argv[4]
    cov = jobs[0]['args']['coverage']
    seeds = sorted({j['args']['seed'] for j in jobs})
    n = len(seeds)
    k7, k6 = math.ceil(7 / 8 * n), math.ceil(6 / 8 * n)
    worlds = {s: json.load(open(os.path.join(ROOT, 'data', 'exp1', f'seed{s}', 'world.json'), encoding='utf-8'))
              for s in seeds}
    trained = {s: {tuple(p) for p in worlds[s]['trained_pairs'][cov]} for s in seeds}
    succ = {s: {p: sorted(b for a, b in trained[s] if a == p) for p in range(30)} for s in seeds}

    def test(s, sp):
        return [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'exp1', f'seed{s}', cov, f'test_{sp}.jsonl'),
                                            encoding='utf-8')]
    dfa = steps(D)
    final = dfa.step.max()
    assert final == max(json.load(open(os.path.join(finished_attempt(run_dir(jobs[0])), 'config.json')))['eval_steps'])
    dfa['margin'] = dfa.lp_first - dfa.comp_lp
    dfa['fail'] = 1 - dfa.gen_ok_here
    df = dfa[dfa.step == final]
    it = items(D, step=final)
    assert set(df.seed) == set(seeds) and set(df.arm) == set(ARMS), 'explore dir does not match the job list'
    assert len(it) == len(jobs) * 2020, len(it)
    R = {}

    # ---- P1 slot binding
    a = it[it.split == 'atomic_only'].copy()
    a['apos'] = a.atomic_pos.map(lambda x: x[0])
    a['first'] = a.apos == 0
    t = a.groupby(['arm', 'first', 'seed']).exact.mean().unstack('first')
    p1 = {arm: {'seeds_first_above_later': int((t.loc[arm][True] > t.loc[arm][False]).sum()),
                'mean_first_minus_later_pp': float(100 * (t.loc[arm][True] - t.loc[arm][False]).mean())} for arm in ARMS}
    R['P1'] = {'by_arm': p1, 'need_seeds': k7, 'need_pp': 30,
               'agrees': all(v['seeds_first_above_later'] >= k7 and v['mean_first_minus_later_pp'] >= 30 for v in p1.values())}

    # ---- P2 same-kind substitutions
    al = a[a.apos > 0]
    cnt, fam, isat = Counter(), Counter(), Counter()
    for r in al[~al.exact].itertuples():
        g_, p, i = r.gen, r.prog, r.apos
        if len(g_) == len(p) and g_[i] != p[i]:
            cnt[r.arm] += 1
            fam[r.arm] += FAM[g_[i]] == FAM[p[i]]
            isat[r.arm] += g_[i] in worlds[r.seed]['atomic_only']
    p2 = {arm: {'n_substitutions': cnt[arm], 'same_family_share': fam[arm] / cnt[arm] if cnt[arm] else None,
                'another_atomic_only_share': isat[arm] / cnt[arm] if cnt[arm] else None} for arm in ARMS}
    R['P2'] = {'by_arm': p2, 'agrees': all(v['n_substitutions'] and v['same_family_share'] >= 0.45
                                           and v['another_atomic_only_share'] < 0.02 for v in p2.values())}

    # ---- P3 trained successors at held-out junctions
    hp = df[(df.split == 'pair') & (df.junction == 1)].copy()
    ff = hp[hp.fail == 1].copy()
    ff['emit_succ'] = [int(g_ in succ[s][p]) for s, p, g_ in zip(ff.seed, ff.prev, ff.gen_here)]
    nfail = {arm: int((ff.arm == arm).sum()) for arm in ARMS}
    p3 = {arm: {'n_fail': nfail[arm], 'trained_successor_share': float(ff[ff.arm == arm].emit_succ.mean())
                if nfail[arm] else None} for arm in ARMS}
    q3 = [arm for arm in ARMS if nfail[arm] >= 30]
    R['P3'] = {'by_arm': p3, 'arms_with_30_failures': q3,
               'agrees': all(p3[arm]['trained_successor_share'] >= 0.70 for arm in q3) if q3 else 'not testable'}

    # ---- P4 wording
    phr = {}
    for s in seeds:
        for sp in ('iid', 'pair', 'atomic'):
            for t_ in test(s, sp):
                parts = t_['prompt'].split('\n')[0][len('Task: '):].rstrip('.').split(', then ')
                for p, ph, tx in zip(t_['prog'], t_['phr'], parts):
                    phr[(p, ph)] = tx

    def toks(s_):
        return set(re.findall(r'[a-z]+', s_.lower())) - STOP

    def sim(b, ph, c):
        tb = toks(phr[(b, ph)])
        return max(len(tb & toks(phr[(c, i)])) / max(1, len(tb | toks(phr[(c, i)]))) for i in range(3) if (c, i) in phr)
    hp['psim'] = [max(sim(t_, ph, c) for c in succ[s][p]) for s, p, t_, ph in zip(hp.seed, hp.prev, hp.tgt, hp.phr)]
    hp['hi'] = hp.psim > 0.3
    ps = hp.groupby(['arm', 'seed', 'hi']).fail.mean().unstack('hi')
    dlt = (ps[True] - ps[False]).dropna()
    p4 = {arm: {'n_fail': nfail[arm], 'seeds_higher_at_high_overlap': int((dlt.loc[arm] > 0).sum()),
                'seeds_lower': int((dlt.loc[arm] < 0).sum()), 'seeds_equal': int((dlt.loc[arm] == 0).sum()),
                'pooled_fail_high': float(hp[(hp.arm == arm) & hp.hi].fail.mean()),
                'pooled_fail_low': float(hp[(hp.arm == arm) & ~hp.hi].fail.mean())} for arm in ARMS}
    R['P4'] = {'by_arm': p4, 'arms_with_30_failures': q3,
               'agrees': all(p4[arm]['seeds_higher_at_high_overlap'] > p4[arm]['seeds_lower'] for arm in q3)
               if q3 else 'not testable'}

    # ---- P5 margin ordering
    med = hp.groupby(['arm', 'seed']).margin.median().unstack('arm')
    ux, xl = int((med.U > med.X).sum()), int((med.X > med.L).sum())
    R['P5'] = {'median_margin_mean_over_seeds': {arm: float(med[arm].mean()) for arm in ARMS},
               'seeds_U_above_X': ux, 'seeds_X_above_L': xl, 'need_seeds': k6, 'agrees': ux >= k6 and xl >= k6}

    # ---- P6 probes
    pr = [json.loads(l) for f in sorted(glob.glob(os.path.join(D, 'probes_[ULXP].jsonl'))) for l in open(f)]
    if pr:
        P_ = pd.DataFrame(pr)
        last = int(P_.layer.max())
        mid = round(0.75 * last)
        assert mid in set(P_.layer), (mid, sorted(set(P_.layer)))
        p6 = {}
        for arm in ARMS:
            x = P_[P_.arm == arm]
            assert set(x[x.layer == last].seed) == set(seeds), 'probe rows missing'
            row = {'n_failed_heldout_positions': int(x[x.layer == last].n_heldout_model_wrong.sum())}
            for nm, ly in (('mid', mid), ('last', last)):
                y = x[(x.layer == ly) & (x.n_heldout_model_wrong > 0)]
                row[f'decoder_right_{nm}'] = float((y.A_heldout_when_model_wrong * y.n_heldout_model_wrong).sum()
                                                   / y.n_heldout_model_wrong.sum()) if len(y) else None
            p6[arm] = row
        q6 = [arm for arm in ARMS if p6[arm]['n_failed_heldout_positions'] >= 50]
        R['P6'] = {'by_arm': p6, 'layer_mid': mid, 'layer_last': last, 'arms_with_50_failed_positions': q6,
                   'agrees': all(p6[arm]['decoder_right_mid'] >= 0.60 and p6[arm]['decoder_right_last']
                                 < p6[arm]['decoder_right_mid'] for arm in q6) if q6 else 'not testable'}
    else:
        R['P6'] = {'agrees': 'no probe results in the explore dir'}

    # ---- P7, P8 from the main analysis
    w = summ['contrasts']['exact']['wiring (gap X - gap L)']
    R['P7'] = {'wiring_per_seed': w['per_seed'], 'seeds_gap_L_above_gap_X': w['n_neg'], 'need_seeds': k6,
               'agrees': w['n_neg'] >= k6}
    dep = {arm: 100 * summ['split_accuracy']['exact'][f'depth.{arm}']['mean'] for arm in ARMS}
    gap = {arm: summ['contrasts']['exact']['gap_pp'][arm]['mean'] for arm in ARMS}
    R['P8'] = {'depth_exact_pct': dep, 'gap_pp': gap,
               'depth_P_above_U_above_X': bool(dep['P'] > dep['U'] > dep['X']), 'gap_P_above_gap_U': bool(gap['P'] > gap['U']),
               'agrees': bool(dep['P'] > dep['U'] > dep['X'] and gap['P'] > gap['U'])}

    # ---- P9 later-fitting runs
    rows = []
    for jb in jobs:
        att = finished_attempt(run_dir(jb))
        spe = json.load(open(os.path.join(att, 'config.json')))['steps_per_epoch']
        Ls = np.array([json.loads(q)['loss'] for q in open(os.path.join(att, 'train_steps.jsonl'), encoding='utf-8')])
        rows.append((jb['args']['arm'], jb['args']['seed'], float(Ls[spe // 2:spe].mean())))
    T = pd.DataFrame(rows, columns=['arm', 'seed', 'loss2']).merge(
        hp.groupby(['arm', 'seed']).fail.mean().rename('heldout_fail').reset_index(), on=['arm', 'seed'])
    rho = {arm: float(T[T.arm == arm].heldout_fail.corr(T[T.arm == arm].loss2, method='spearman')) for arm in ARMS}
    npos = sum(1 for arm in ('L', 'X', 'P') if rho[arm] > 0)        # nan > 0 is False
    R['P9'] = {'spearman': {k_: (None if np.isnan(v) else v) for k_, v in rho.items()}, 'arms_positive_of_L_X_P': npos,
               'agrees': npos >= 2}

    res = {'jobs': sys.argv[1], 'model': summ['model'], 'n_seeds': n, 'final_step': int(final), 'predictions': R}
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)
    print(json.dumps(res, indent=1))
    print('\nSUMMARY', summ['model'], {k_: v['agrees'] for k_, v in R.items()})


if __name__ == '__main__':
    main()
