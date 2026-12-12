"""Exploratory (post hoc) cuts for ONE model's main runs, from the tables of explore_build.py. Read-only.

    python analysis/explore_cuts.py configs/jobs/<list>.json analysis/results/<explore dir>  > cuts.txt

First written and run on Qwen on 2026-12-11, after the Qwen main scores were unblinded and before any Gemma,
SmolLM3, scratch or Inkling main score was opened. Nothing here enters PLAN.md's decision rule.
"""
import itertools
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from analyze_main import seed_stats  # noqa: E402
from explore_load import ARMS, KEYS, items, steps  # noqa: E402
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402
from algenv.primitives import run as run_prims  # noqa: E402

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
pd.set_option('display.float_format', lambda x: '%.3f' % x)

FAMILIES = {'arith': ['inc', 'dec', 'double', 'negate', 'square', 'halve', 'mod3', 'abs'],
            'reorder': ['reverse', 'sort_asc', 'sort_desc', 'rotl', 'rotr', 'swap_ends', 'swap_pairs'],
            'running': ['cumsum', 'cummax', 'add_index', 'diff_prev', 'sub_from_max'],
            'select': ['drop_first', 'drop_last', 'take3', 'last3', 'even_pos', 'keep_even', 'keep_pos', 'dedupe'],
            'grow': ['dup_each', 'append_len']}
FAM = {KEYS.index(k): f for f, ks in FAMILIES.items() for k in ks}
STOP = {'the', 'a', 'an', 'of', 'to', 'by', 'each', 'every', 'in', 'it', 'its', 'list', 'then', 'and', 'from', 'so',
        'far', 'with', 'one', 'is', 'that', 'are', 'for', 'at', 'on'}
CON = {'closure X-U': ('X', 'U'), 'wiring X-L': ('X', 'L'), 'vocab L-U': ('L', 'U'), 'brevity P-U': ('P', 'U')}


def H(t):
    print('\n' + '=' * 110 + '\n' + t + '\n' + '=' * 110)


def fm(st):
    return (f"{st['mean']:+.2f} [{st['ci95'][0]:+.2f},{st['ci95'][1]:+.2f}] p={st['signflip_p']:.3f} "
            f"(+{st['n_pos']}/-{st['n_neg']})")


def main():
    jobs = json.load(open(sys.argv[1], encoding='utf-8'))
    D = sys.argv[2]
    cov = jobs[0]['args']['coverage']
    seeds = sorted({j['args']['seed'] for j in jobs})
    final = max(json.load(open(os.path.join(finished_attempt(run_dir(jobs[0])), 'config.json')))['eval_steps'])
    worlds = {s: json.load(open(os.path.join(ROOT, 'data', 'exp1', f'seed{s}', 'world.json'), encoding='utf-8'))
              for s in seeds}
    trained = {s: {tuple(p) for p in worlds[s]['trained_pairs'][cov]} for s in seeds}
    succ = {s: {p: sorted(b for a, b in trained[s] if a == p) for p in range(30)} for s in seeds}

    def test(s, sp):
        return [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'exp1', f'seed{s}', cov, f'test_{sp}.jsonl'),
                                            encoding='utf-8')]
    dfa = steps(D)
    dfa['margin'] = dfa.lp_first - dfa.comp_lp
    dfa['fail'] = 1 - dfa.gen_ok_here
    df = dfa[dfa.step == final]
    it = items(D, step=final)

    # ---------------------------------------------------------------- 1 junction margin
    H('1. JUNCTION MARGIN: log-prob of the target primitive minus the best trained successor of the previous one\n'
      '   (teacher-forced, first sub-token; a competitor outside the saved top-20 gets the 20th value as a bound)')
    j = df[(df.i > 0) & (df.split.isin(['iid', 'pair']))].copy()
    j['kind'] = np.where(j.split == 'iid', 'iid trained junction',
                         np.where(j.junction == 1, 'pair HELD-OUT junction', 'pair trained junction'))
    j['p'] = np.exp(j.lp_first)
    print('share of positions where the competitor is a bound:')
    print(j.groupby(['kind', 'arm']).comp_bound.mean().unstack('arm')[ARMS].to_string())
    print('median margin (nats), median over items then mean over seeds:')
    print(j.groupby(['kind', 'arm', 'seed']).margin.median().groupby(['kind', 'arm']).mean().unstack('arm')[ARMS].to_string())
    print('mean P(target primitive):')
    print(j.groupby(['kind', 'arm', 'seed']).p.mean().groupby(['kind', 'arm']).mean().unstack('arm')[ARMS].to_string())
    h = j[j.kind == 'pair HELD-OUT junction']
    print('held-out junction, per-seed median margin:')
    print(h.groupby(['arm', 'seed']).margin.median().unstack('seed').reindex(ARMS).to_string())
    print('held-out junction, pooled margin quantiles:')
    print(h.groupby('arm').margin.quantile([.01, .05, .25, .5, .75]).unstack().reindex(ARMS).to_string())
    for col, agg, lab in (('lp_word', 'mean', 'mean log-prob of the primitive name (nats)'),
                          ('margin', 'median', 'median margin (nats)')):
        iid = j[j.split == 'iid'].groupby(['arm', 'seed'])[col].agg(agg).unstack('arm')
        ho = h.groupby(['arm', 'seed'])[col].agg(agg).unstack('arm')
        g = iid - ho
        print(f'CONTINUOUS gap = IID junction minus held-out junction, {lab}; per seed:')
        print(g[ARMS].T.round(2).to_string())
        for nm, (a, b) in CON.items():
            print(f'   {nm}: {fm(seed_stats((g[a] - g[b]).values))}')
    jj = dfa[(dfa.i > 0) & (dfa.split == 'pair') & (dfa.junction == 1) & (dfa.step > 0)].copy()
    jj['p'] = np.exp(jj.lp_first)
    print('held-out junction over training, mean P(target):')
    print(jj.groupby(['arm', 'step', 'seed']).p.mean().groupby(['arm', 'step']).mean().unstack('step').reindex(ARMS).to_string())
    print('held-out junction over training, median margin:')
    print(jj.groupby(['arm', 'step', 'seed']).margin.median().groupby(['arm', 'step']).mean().unstack('step').reindex(ARMS).to_string())

    # ---------------------------------------------------------------- 2 cross-arm pairing
    H('2. CROSS-ARM PAIRING at the held-out junction (the same latent item is in all four arms)')
    hp = df[(df.split == 'pair') & (df.junction == 1)].copy()
    w = hp.pivot_table(index=['seed', 'k'], columns='arm', values=['fail', 'margin', 'gen_here'])
    f = w['fail']
    print('failures:', f.sum().to_dict(), 'of', len(f))
    for a, b in itertools.combinations(ARMS, 2):
        both = ((f[a] == 1) & (f[b] == 1)).sum()
        e2 = sum(f.loc[s][a].mean() * f.loc[s][b].mean() * len(f.loc[s]) for s in seeds)
        same = ((f[a] == 1) & (f[b] == 1) & (w['gen_here'][a] == w['gen_here'][b])).sum()
        print(f'  {a}&{b}: both fail {both}; expected if independent within seed {e2:.1f}; same wrong primitive {same}')
    m = w['margin']
    print('Spearman of margins across arms (within seed, mean over seeds):')
    print(pd.DataFrame({b: {a: np.mean([m.loc[s][[a, b]].corr(method='spearman').iloc[0, 1] for s in seeds])
                            for a in ARMS} for b in ARMS}).reindex(ARMS).round(2).to_string())
    e = hp.groupby(['arm', 'seed']).fail.mean().unstack('arm')[ARMS]
    print('seed-level failure rate by arm:')
    print(e.T.round(3).to_string())
    print('Spearman across seeds:')
    print(e.corr(method='spearman').round(2).to_string())

    # ---------------------------------------------------------------- 3 the held-out pair as the unit; predictors
    H('3. WHAT CARRIES THE FAILURES: the held-out pair, and the wording of the target step')
    g = df[(df.junction == 1) & (df.split.isin(['pair', 'pair_d2']))].groupby(
        ['arm', 'seed', 'prev', 'tgt', 'split']).agg(fail=('fail', 'mean'), margin=('margin', 'mean')).unstack('split').dropna()
    for arm in ARMS:
        x = g.loc[arm]
        f3, f2 = x[('fail', 'pair')] > 0.5, x[('fail', 'pair_d2')] > 0.5
        print(f'  {arm}: same held-out pair at depth 3 and depth 2 (n {len(x)}): fail d3 {f3.mean():.3f}, d2 {f2.mean():.3f}, '
              f'P(fail d3 | fail d2) {f3[f2].mean() if f2.sum() else float("nan"):.2f}, P(fail d3 | ok d2) {f3[~f2].mean():.3f}, '
              f'margin corr {np.corrcoef(x[("margin", "pair")], x[("margin", "pair_d2")])[0, 1]:.2f}')
    phr = {}
    for s in seeds:
        for sp in ('iid', 'pair', 'atomic'):
            for t in test(s, sp):
                parts = t['prompt'].split('\n')[0][len('Task: '):].rstrip('.').split(', then ')
                for p, ph, tx in zip(t['prog'], t['phr'], parts):
                    phr[(p, ph)] = tx

    def toks(s_):
        return set(re.findall(r'[a-z]+', s_.lower())) - STOP

    def sim(b, ph, c):
        tb = toks(phr[(b, ph)])
        return max(len(tb & toks(phr[(c, i)])) / max(1, len(tb | toks(phr[(c, i)]))) for i in range(3) if (c, i) in phr)
    hp['samefam'] = [int(any(FAM[c] == FAM[t] for c in succ[s][p])) for s, p, t in zip(hp.seed, hp.prev, hp.tgt)]
    hp['psim'] = [max(sim(t, ph, c) for c in succ[s][p]) for s, p, t, ph in zip(hp.seed, hp.prev, hp.tgt, hp.phr)]
    hp['psim_bin'] = pd.cut(hp.psim, [-.01, 0.0, 0.15, 0.3, 1.0], labels=['0', '0-.15', '.15-.3', '>.3'])
    print('failure rate by whether a trained successor of the previous primitive is in the target\'s function family:')
    print(hp.groupby(['arm', 'samefam']).fail.mean().unstack().reindex(ARMS).to_string())
    print('failure rate by word overlap (Jaccard) between the target step\'s phrase and the closest trained-successor phrase:')
    print(hp.groupby(['arm', 'psim_bin'], observed=True).fail.mean().unstack().reindex(ARMS).to_string())
    print('n per bin:', hp[hp.arm == ARMS[0]].groupby('psim_bin', observed=True).size().to_dict())
    print('median margin by overlap bin:')
    print(hp.groupby(['arm', 'psim_bin'], observed=True).margin.median().unstack().reindex(ARMS).to_string())
    hp['hi'] = hp.psim > 0.3
    ps = hp.groupby(['arm', 'seed', 'hi']).fail.mean().unstack('hi')
    print('per seed, failure rate overlap >.3 minus overlap <=.3:')
    print((ps[True] - ps[False]).unstack('seed').reindex(ARMS).round(2).to_string())
    ff = hp[hp.fail == 1].copy()
    ff['emit_succ'] = [int(g_ in succ[s][p]) for s, p, g_ in zip(ff.seed, ff.prev, ff.gen_here)]

    def closer(s, p, t, ph, g_):
        c = succ[s][p]
        if g_ not in c:
            return np.nan
        o = [x for x in c if x != g_][0]
        a_, b_ = sim(t, ph, g_), sim(t, ph, o)
        return np.nan if a_ == b_ else float(a_ > b_)
    ff['closer'] = [closer(*x) for x in zip(ff.seed, ff.prev, ff.tgt, ff.phr, ff.gen_here)]
    print('failures: emitted a trained successor of the previous primitive:', ff.groupby('arm').emit_succ.mean().round(3).to_dict())
    print('failures: of the two trained successors, emitted the one whose phrase is closer to the target\'s:',
          ff.groupby('arm').closer.agg(['mean', 'count']).round(3).to_dict('index'))
    print('failure by phrasing index:')
    print(hp.groupby(['arm', 'phr']).fail.mean().unstack().reindex(ARMS).to_string())
    print('failure by junction position (1 = step 1>2, 2 = step 2>3):')
    print(hp.groupby(['arm', 'i']).fail.mean().unstack().reindex(ARMS).to_string())

    # ---------------------------------------------------------------- 4 depth
    H('4. DEPTH SPLIT (every junction trained; training depth is at most 3)')
    d = it[it.split == 'depth'].copy()
    d['depth'] = d.prog.map(len)
    d['glen'] = d.gen.map(len)
    print('generated number of steps by target depth:')
    print(d.groupby(['arm', 'depth', 'glen']).size().unstack('glen', fill_value=0).reindex(ARMS, level=0).to_string())

    def kind(r):
        g_, p = r.gen, r.prog
        if g_ == p:
            return 'exact'
        if len(g_) < len(p):
            if g_ == p[:len(g_)]:
                return 'short: correct prefix (stopped early)'
            itp = iter(p)
            return 'short: dropped inner steps' if all(x in itp for x in g_) else 'short: other'
        return 'same length, wrong primitive(s)' if len(g_) == len(p) else 'longer'
    d['kind'] = d.apply(kind, axis=1)
    print('outcome share by arm:')
    print((d.groupby(['kind', 'arm']).size().unstack('arm', fill_value=0)[ARMS] / (len(d) / len(ARMS))).round(3).to_string())
    dd = df[(df.split == 'depth') & (df.i >= 1)].copy()
    dd['pstop'] = np.exp(dd.stop_lp)
    dd['p'] = np.exp(dd.lp_first)
    print('teacher-forced P(stop) at the decision to write 0-based step i:')
    print(dd.groupby(['arm', 'i']).pstop.mean().unstack('i').reindex(ARMS).to_string())
    print('teacher-forced P(correct primitive) at step i:')
    print(dd.groupby(['arm', 'i']).p.mean().unstack('i').reindex(ARMS).to_string())
    print('per seed, P(stop) at i=3:')
    print(dd[dd.i == 3].groupby(['arm', 'seed']).pstop.mean().unstack('seed').reindex(ARMS).round(2).to_string())
    rows, cache = [], {}
    for r in it[it.split.isin(['depth', 'depth_pair'])].itertuples():
        p = tuple(r.prog)
        key = (r.seed, p)
        if key not in cache:
            hid = worlds[r.seed]['hidden_inputs']
            full = [run_prims(list(p), xs) for xs in hid]
            cache[key] = [[run_prims(list(p[:i] + p[i + 1:]), xs) for xs in hid] == full for i in range(len(p))]
        for i in range(len(p)):
            rows.append((r.arm, r.seed, len(p), i, cache[key][i], len(r.gen) == len(p) - 1 and list(p[:i] + p[i + 1:]) == r.gen))
    R = pd.DataFrame(rows, columns=['arm', 'seed', 'depth', 'i', 'neutral', 'deleted'])

    def strat(x):
        g_ = x.groupby(['depth', 'i', 'neutral']).deleted.agg(['mean', 'size']).unstack('neutral').dropna()
        wt = np.minimum(g_[('size', True)], g_[('size', False)])
        return pd.Series({'redundant step': (g_[('mean', True)] * wt).sum() / wt.sum(),
                          'needed step': (g_[('mean', False)] * wt).sum() / wt.sum()})
    print(f'redundancy check: share of steps whose deletion leaves the outputs unchanged {R.neutral.mean():.3f};')
    print('P(output = target with exactly that step deleted), stratified by depth and position:')
    print(pd.DataFrame({a: strat(R[R.arm == a]) for a in ARMS}).T.to_string())

    # ---------------------------------------------------------------- 5 atomic-only
    H('5. ATOMIC-ONLY SPLIT (3 primitives per seed seen in training only alone, i.e. only as a first and last step)')
    a = it[it.split == 'atomic_only'].copy()
    a['depth'] = a.prog.map(len)
    a['apos'] = a.atomic_pos.map(lambda x: x[0])
    print('exact by depth and position of the atomic-only primitive (0 = first):')
    print(a.groupby(['arm', 'depth', 'apos']).exact.mean().unstack(['depth', 'apos']).reindex(ARMS).round(2).to_string())
    a['first'] = a.apos == 0
    print('per seed:')
    print(a.groupby(['arm', 'first', 'seed']).exact.mean().unstack('seed').round(2).to_string())

    def akind(r):
        g_, p, i, s = r.gen, r.prog, r.apos, r.seed
        if g_ == p:
            return 'exact'
        if len(g_) == len(p):
            if g_[i] != p[i] and all(g_[q] == p[q] for q in range(len(p)) if q != i):
                c = g_[i]
                if i > 0 and (p[i - 1], c) in trained[s]:
                    return 'substituted by a trained successor of the previous step'
                return 'substituted by another primitive'
            return 'atomic-only step right, other step wrong' if g_[i] == p[i] else 'atomic-only step and another wrong'
        return 'atomic-only step skipped' if (len(g_) == len(p) - 1 and g_ == p[:i] + p[i + 1:]) else 'other length'
    a['kind'] = a.apply(akind, axis=1)
    print('outcome share, atomic-only primitive at a LATER position:')
    al = a[a.apos > 0]
    print((al.groupby(['kind', 'arm']).size().unstack('arm', fill_value=0)[ARMS] / (len(al) / len(ARMS))).round(3).to_string())
    n, fam, isat, pairs = Counter(), Counter(), Counter(), Counter()
    for r in al[~al.exact].itertuples():
        g_, p, i = r.gen, r.prog, r.apos
        if len(g_) == len(p) and g_[i] != p[i]:
            n[r.arm] += 1
            fam[r.arm] += FAM[g_[i]] == FAM[p[i]]
            isat[r.arm] += g_[i] in worlds[r.seed]['atomic_only']
            pairs[(KEYS[p[i]], KEYS[g_[i]])] += 1
    print('substitutions at later positions: n', dict(n), '; same function family', {k: round(fam[k] / n[k], 2) for k in n},
          '; another atomic-only primitive', {k: round(isat[k] / n[k], 3) for k in n})
    base = np.mean([FAM[x] == FAM[y] for x in range(30) for y in range(30) if x != y])
    print(f'(same-family share for a random other primitive: {base:.2f})')
    print('most common target -> written, all arms:', pairs.most_common(14))

    def nxt(r):
        g_, p, i = r.gen, r.prog, r.apos
        if i >= len(p) - 1 or len(g_) <= i + 1 or g_[:i + 1] != p[:i + 1]:
            return np.nan
        return float(g_[i + 1] == p[i + 1])
    a['next_ok'] = a.apply(nxt, axis=1)
    print('after a correctly written atomic-only primitive, is the NEXT step right (a predecessor never seen as one)?')
    print(a.groupby('arm').next_ok.agg(['mean', 'count']).reindex(ARMS).to_string())
    x = df[(df.split == 'atomic_only') & (df.atomic_here == 1)].copy()
    x['later'] = x.i > 0
    x['p'] = np.exp(x.lp_first)
    print('teacher-forced P(atomic-only primitive) by position:')
    print(x.groupby(['arm', 'later']).p.mean().unstack().reindex(ARMS).to_string())
    z = dfa[(dfa.split == 'atomic_only') & (dfa.atomic_here == 1) & (dfa.i > 0) & (dfa.step > 0)].copy()
    z['p'] = np.exp(z.lp_first)
    print('the same at later positions, over training:')
    print(z.groupby(['arm', 'step']).p.mean().unstack().reindex(ARMS).to_string())

    # ---------------------------------------------------------------- 6 return field in X
    if 'X' in ARMS:
        H('6. ARM X: the return field on depth-3 chains A>B>A')
        rows = []
        for jb in jobs:
            ar = jb['args']
            if ar['arm'] != 'X':
                continue
            s = ar['seed']
            att = finished_attempt(run_dir(jb))
            of = worlds[s]['out_fields']
            for sp in ('iid', 'pair'):
                T = test(s, sp)
                zz = np.load(os.path.join(att, 'eval', f'step_{final:06d}', sp + '.npz'))
                ids, widx, off = zz['target_ids'], zz['word_index'], zz['item_offsets']
                ft = {}
                for k, t in enumerate(T):
                    words = t['targets']['X'].split()
                    wv = widx[off[k]:off[k + 1]]
                    for p in np.flatnonzero(np.r_[True, wv[1:] != wv[:-1]] & (wv >= 0)):
                        ft[int(ids[off[k] + p])] = words[wv[p]]
                for k, t in enumerate(T):
                    p = t['prog']
                    words = t['targets']['X'].split()
                    wv = widx[off[k]:off[k + 1]]
                    pos = off[k] + np.flatnonzero(wv == len(words) - 1)[0]
                    top = ft.get(int(zz['topk_ids'][pos][0]), '?')
                    lab = 'last' if top == of[p[2]] else 'middle' if top == of[p[1]] else 'first' if top == of[p[0]] else 'other'
                    rows.append((s, sp, p[0] == p[2], lab, float(np.exp(zz['target_logprob'][pos]))))
        X = pd.DataFrame(rows, columns=['seed', 'split', 'aba', 'top1', 'p_target'])
        print('top-1 field at the return position (last = correct):')
        print(X.groupby(['split', 'aba', 'top1']).size().unstack(fill_value=0).to_string())
        print('A>B>A items per seed: n and mean P(correct field):')
        print(X[X.aba].groupby('seed').p_target.agg(['size', 'mean']).T.round(3).to_string())

    # ---------------------------------------------------------------- 7 step 0 and training
    H('7. BEFORE TRAINING (step-0 eval) AND TRAINING DYNAMICS')
    rows, trows = [], []
    for jb in jobs:
        ar = jb['args']
        s, arm = ar['seed'], ar['arm']
        att = finished_attempt(run_dir(jb))
        wd = worlds[s]
        T = test(s, 'iid')
        zz = np.load(os.path.join(att, 'eval', 'step_000000', 'iid.npz'))
        widx, off, lp = zz['word_index'], zz['item_offsets'], zz['target_logprob']
        prim = set(wd['prim_names'])
        fld = set(wd['in_fields']) | set(wd['out_fields']) | {wd['shared_in'], wd['shared_out']}
        for k, t in enumerate(T):
            words = t['targets'][arm].split()
            wv, l = widx[off[k]:off[k + 1]], lp[off[k]:off[k + 1]]
            cls = np.array(['eos' if q < 0 else 'prim' if words[q] in prim else 'field' if words[q] in fld else 'syntax' for q in wv])
            rows.append((arm, float(l.sum()), len(l), l[cls == 'prim'].sum(), (cls == 'prim').sum(), l[cls == 'field'].sum(),
                         (cls == 'field').sum(), l[cls == 'syntax'].sum(), (cls == 'syntax').sum()))
        tr = [json.loads(q) for q in open(os.path.join(att, 'train_steps.jsonl'), encoding='utf-8')]
        Ls = np.array([q['loss'] for q in tr])
        G = np.array([q['grad_norm'] for q in tr])
        r = {'arm': arm, 'seed': s}
        for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 160), (161, len(Ls))):
            r[f'loss {lo}-{hi}'] = Ls[lo - 1:hi].mean()
        r['first step loss<0.1'] = int(np.argmax(Ls < 0.1)) + 1
        r['first step loss<0.01'] = int(np.argmax(Ls < 0.01)) + 1
        r['grad norm 21-80'] = G[20:80].mean()
        r['steps_per_epoch'] = json.load(open(os.path.join(att, 'config.json')))['steps_per_epoch']
        # the window PREDICTIONS_from_qwen.md names for other models (Qwen: steps 41-80, the same as 'loss 41-80');
        # added 2026-12-12 before any Gemma, SmolLM3 or scratch score was read
        r['loss epoch-1 2nd half'] = Ls[r['steps_per_epoch'] // 2:r['steps_per_epoch']].mean()
        trows.append(r)
    S = pd.DataFrame(rows, columns=['arm', 'tot', 'ntok', 'prim', 'nprim', 'field', 'nfield', 'syn', 'nsyn'])
    g = S.groupby('arm').sum()
    print('step 0, IID targets (nats):')
    print(pd.DataFrame({'per item': S.groupby('arm').tot.mean(), 'tokens': S.groupby('arm').ntok.mean(),
                        'per token': g.tot / g.ntok, 'primitive-name tokens': g.prim / g.nprim,
                        'field-name tokens': g.field / g.nfield, 'syntax tokens': g.syn / g.nsyn}).reindex(ARMS).round(2).to_string())
    T = pd.DataFrame(trows)
    print('train loss by step window, mean over seeds:')
    print(T.groupby('arm').mean(numeric_only=True).drop(columns='seed').reindex(ARMS).round(4).T.to_string())
    pr = hp.groupby(['arm', 'seed']).fail.mean().rename('heldout_fail').reset_index()
    m = T.merge(pr, on=['arm', 'seed'])
    print('within-arm Spearman across seeds, held-out junction failure rate against early-training numbers:')
    for arm in ARMS:
        x = m[m.arm == arm]
        print('  ', arm, {c: round(float(x.heldout_fail.corr(x[c], method='spearman')), 2)
                          for c in ['loss 21-40', 'loss 41-80', 'first step loss<0.1', 'first step loss<0.01', 'grad norm 21-80']})
    print('per run:')
    print(m[['arm', 'seed', 'heldout_fail', 'loss 41-80', 'first step loss<0.01']].pivot(index='seed', columns='arm')
          .reindex(columns=ARMS, level=1).round(3).to_string())
    print('within-arm Spearman across seeds, held-out junction failure rate against loss in the second half of epoch 1:')
    for arm in ARMS:
        x = m[m.arm == arm]
        print('  ', arm, round(float(x.heldout_fail.corr(x['loss epoch-1 2nd half'], method='spearman')), 2))


if __name__ == '__main__':
    main()
