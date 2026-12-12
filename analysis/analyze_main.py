"""Main-batch analysis for ONE model, from saved files only (PLAN.md "Estimand and decision rule").

    python analysis/analyze_main.py configs/jobs/main_qwen_gc.json

Reads only the runs named by the job list (run_dir + finished_attempt), so other models' folders stay unopened.
Reads: config.json, provenance.json, data_manifest.json, eval_summary.jsonl, train_steps.jsonl and the final-step
eval/<split>.jsonl rows; the seed's test_<split>.jsonl and world.json for the latent programs.
Does not open: eval .npz arrays (per-token log-probabilities), probes/final.npz, adapters, final_state.pt.
Writes analysis/results/<jobs-name>_<timestamp>/{per_run.jsonl, summary.json, report.md}. Nothing is modified.
"""
import datetime
import hashlib
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402

ARMS = ['U', 'L', 'X', 'P']
SPLITS = ['atomic', 'iid', 'pair', 'pair_d2', 'atomic_only', 'depth', 'depth_pair']
N_ROWS = {'atomic': 90, 'iid': 300, 'pair': 300, 'pair_d2': 150, 'atomic_only': 180, 'depth': 500,
          'depth_pair': 500}
SCORES = ['exact', 'exact_tf', 'exec_match']
CONTRASTS = {'closure (gap X - gap U)': ('X', 'U'), 'wiring (gap X - gap L)': ('X', 'L'),
             'vocabulary (gap L - gap U)': ('L', 'U'), 'brevity (gap P - gap U)': ('P', 'U')}
N_BOOT = 4000


def jl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def seed_stats(d):
    """Seed-level inference on paired differences (percentage points): mean, t-interval, exact sign-flip p."""
    d = np.asarray(d, float)
    n = len(d)
    m, sd = d.mean(), d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    signs = np.array(list(itertools.product([1, -1], repeat=n)))
    flipped = np.abs((signs * d).mean(1))
    p = float((flipped >= abs(m) - 1e-12).mean())
    return {'per_seed': [round(float(x), 3) for x in d], 'mean': float(m), 'sd': float(sd),
            'ci95': [float(m - half), float(m + half)], 'signflip_p': p, 'n_flips': len(signs),
            'n_pos': int((d > 0).sum()), 'n_neg': int((d < 0).sum()), 'n_zero': int((d == 0).sum())}


def pred_prims(text, names):
    return [names[t] for t in text.split() if t in names]


def main():
    jobs_path = sys.argv[1]
    jobs = json.load(open(jobs_path, encoding='utf-8'))
    models = {j['args']['model'] for j in jobs}
    assert len(models) == 1, f'one model per analysis, got {models}'
    model = models.pop()
    coverage = jobs[0]['args']['coverage']
    problems, notes = [], []

    # ------------------------------------------------------------------ load, with integrity checks
    runs = {}                       # (arm, seed) -> dict
    for j in jobs:
        a = j['args']
        att = finished_attempt(run_dir(j))
        assert att is not None, f'unfinished: {run_dir(j)}'
        cfg = json.load(open(os.path.join(att, 'config.json'), encoding='utf-8'))
        prov = json.load(open(os.path.join(att, 'provenance.json'), encoding='utf-8'))
        man = json.load(open(os.path.join(att, 'data_manifest.json'), encoding='utf-8'))
        step = cfg['stop_at']
        assert step == cfg['total_steps'] and cfg['eval_steps'][-1] == step
        ev = {s: jl(os.path.join(att, 'eval', f'step_{step:06d}', f'{s}.jsonl')) for s in SPLITS}
        for s in SPLITS:
            if len(ev[s]) != N_ROWS[s]:
                problems.append(f'{a["arm"]} seed {a["seed"]} {s}: {len(ev[s])} rows, want {N_ROWS[s]}')
        runs[(a['arm'], a['seed'])] = {'att': att, 'cfg': cfg, 'prov': prov, 'man': man, 'ev': ev,
                                       'summ': jl(os.path.join(att, 'eval_summary.jsonl')),
                                       'train': jl(os.path.join(att, 'train_steps.jsonl'))}
    seeds = sorted({s for (_, s) in runs})
    assert set(runs) == {(a, s) for a in ARMS for s in seeds}, 'job list is not a full arm x seed grid'

    src = {json.dumps(r['prov']['source_sha256'], sort_keys=True) for r in runs.values()}
    if len(src) != 1:
        problems.append(f'{len(src)} distinct source-hash sets across runs')
    pk = {json.dumps(r['prov']['packages'], sort_keys=True) for r in runs.values()}
    if len(pk) != 1:
        problems.append(f'{len(pk)} distinct package sets across runs')
    vary = Counter()
    ref = next(iter(runs.values()))['cfg']
    for r in runs.values():
        for k in set(ref) | set(r['cfg']):
            if r['cfg'].get(k) != ref.get(k):
                vary[k] += 1
    allowed = {'arm', 'seed', 'attempt_dir', 'gpu_mem_cap_gb'}
    if set(vary) - allowed:
        problems.append(f'config keys that differ beyond {sorted(allowed)}: {sorted(set(vary) - allowed)}')
    caps = {k: r['cfg'].get('gpu_mem_cap_gb') for k, r in runs.items()}
    if len(set(caps.values())) > 1:
        notes.append('gpu_mem_cap_gb differs across runs: ' + '; '.join(
            f'{c}: ' + ' '.join(f'{a}{s}' for (a, s) in sorted(caps, key=lambda t: (t[1], ARMS.index(t[0])))
                                if caps[(a, s)] == c) for c in sorted(set(caps.values()))))

    tests, worlds = {}, {}
    for s in seeds:
        mans = [runs[(a, s)]['man'] for a in ARMS]
        tf = [{k: v for k, v in m['files'].items() if '/test_' in k or k == 'world.json'} for m in mans]
        if any(t != tf[0] for t in tf):
            problems.append(f'seed {s}: test-file hashes differ across arms')
        sd = os.path.join(ROOT, 'data', 'exp1', f'seed{s}')
        for k, want in tf[0].items():
            if sha256(os.path.join(sd, k)) != want:
                problems.append(f'seed {s}: {k} on disk does not match the run manifest')
        worlds[s] = json.load(open(os.path.join(sd, 'world.json'), encoding='utf-8'))
        tests[s] = {sp: jl(os.path.join(sd, coverage, f'test_{sp}.jsonl')) for sp in SPLITS}
        trained = {tuple(p) for p in worlds[s]['trained_pairs'][coverage]}
        for sp in SPLITS:
            ids = [t['id'] for t in tests[s][sp]]
            for a in ARMS:
                if [r['id'] for r in runs[(a, s)]['ev'][sp]] != ids:
                    problems.append(f'seed {s} arm {a} {sp}: eval ids do not join to the test file')
        for t in tests[s]['pair']:
            h = t['heldout_pos'][0]
            pairs = list(zip(t['prog'], t['prog'][1:]))
            assert len(t['heldout_pos']) == 1 and pairs[h] not in trained and \
                all(p in trained for i, p in enumerate(pairs) if i != h), 'heldout_pos is not the held-out pair'
        for t in tests[s]['iid']:
            assert all(p in trained for p in zip(t['prog'], t['prog'][1:]))

    # ------------------------------------------------------------------ per-run numbers
    per_run = []
    acc = {sc: defaultdict(dict) for sc in SCORES}       # score -> (arm, split) -> seed -> fraction
    for (arm, s), r in sorted(runs.items(), key=lambda t: (t[0][1], ARMS.index(t[0][0]))):
        row = {'model': model, 'arm': arm, 'seed': s, 'attempt': os.path.relpath(r['att'], ROOT),
               'gpu_mem_cap_gb': r['cfg'].get('gpu_mem_cap_gb')}
        for sp in SPLITS:
            for sc in SCORES:
                v = float(np.mean([x[sc] for x in r['ev'][sp]]))
                row[f'{sp}.{sc}'] = v
                acc[sc][(arm, sp)][s] = v
        atom = r['ev']['atomic']
        comp = [x['exact'] for x in atom if not x['atomic_pos']]
        aonly = [x['exact'] for x in atom if x['atomic_pos']]
        row.update(atomic_composed=float(np.mean(comp)), n_atomic_composed=len(comp),
                   atomic_only_d1_all_correct=bool(all(aonly)), n_atomic_only_d1=len(aonly),
                   gap_pp=100 * (row['iid.exact'] - row['pair.exact']),
                   tf_gen_disagree=sum(x.get('tf_gen_disagree', 0) for x in r['summ']
                                       if x['step'] == r['cfg']['stop_at']),
                   n_not_eos=sum(not x['hit_eos'] for sp in SPLITS for x in r['ev'][sp]),
                   train_loss_last_epoch=float(np.mean([t['loss'] for t in r['train'][-r['cfg']['steps_per_epoch']:]])),
                   n_train_rows=len(r['train']))
        for hp in (0, 1):
            xs = [x['exact'] for x in r['ev']['pair'] if x['heldout_pos'] == [hp]]
            row[f'pair.heldout_pos{hp}'] = float(np.mean(xs))
            row[f'pair.n_heldout_pos{hp}'] = len(xs)
        for sp in ('depth', 'depth_pair'):
            for d in range(4, 9):
                row[f'{sp}.d{d}'] = float(np.mean([x['exact'] for x in r['ev'][sp] if x['depth'] == d]))
        for d in (2, 3):
            row[f'atomic_only.d{d}'] = float(np.mean([x['exact'] for x in r['ev']['atomic_only']
                                                      if x['depth'] == d]))
        per_run.append(row)
    R = {(x['arm'], x['seed']): x for x in per_run}

    def col(arm, key, scale=100.0):
        return np.array([R[(arm, s)][key] for s in seeds]) * scale

    # ------------------------------------------------------------------ gate
    gate = {}
    for arm in ARMS:
        g = {}
        for key, name in (('atomic_composed', 'atomic_composed'), ('iid.exact', 'iid')):
            v = col(arm, key, 1.0)
            g[name] = {'mean': float(v.mean()), 'min_seed': float(v.min()), 'per_seed': [float(x) for x in v]}
        g['atomic_only_gate_failed_seeds'] = [s for s in seeds if not R[(arm, s)]['atomic_only_d1_all_correct']]
        gate[arm] = g
    gate_mean_ok = all(gate[a][m]['mean'] >= 0.95 for a in ARMS for m in ('atomic_composed', 'iid'))
    gate_seed_ok = all(gate[a][m]['min_seed'] >= 0.95 for a in ARMS for m in ('atomic_composed', 'iid'))

    # ------------------------------------------------------------------ gaps and contrasts
    def contrasts(score):
        gap = {a: 100 * np.array([acc[score][(a, 'iid')][s] - acc[score][(a, 'pair')][s] for s in seeds])
               for a in ARMS}
        out = {'gap_pp': {a: seed_stats(gap[a]) for a in ARMS}}
        for name, (hi, lo) in CONTRASTS.items():
            out[name] = seed_stats(gap[hi] - gap[lo])
        return out
    con = {sc: contrasts(sc) for sc in SCORES}
    c = con['exact']
    clo, wir = c['closure (gap X - gap U)'], c['wiring (gap X - gap L)']
    err = {a: float(100 - col(a, 'pair.exact').mean()) for a in ARMS}
    rel_red = (err['X'] - err['U']) / err['X'] if err['X'] > 0 else None
    closure_ci_excl0 = clo['ci95'][0] > 0 or clo['ci95'][1] < 0
    wiring_ci_excl0 = wir['ci95'][0] > 0 or wir['ci95'][1] < 0
    share = wir['mean'] / clo['mean'] if clo['mean'] != 0 else None
    criteria = {
        'closure_at_least_10_and_ci_excludes_0': bool(clo['mean'] >= 10 and clo['ci95'][0] > 0),
        'pair_error_pct': err, 'relative_pair_error_reduction_X_to_U': rel_red,
        'relative_reduction_at_least_25pct': bool(rel_red is not None and rel_red >= 0.25),
        'wiring_ci_excludes_0': bool(wiring_ci_excl0), 'wiring_share': share,
        'wiring_share_informative': bool(closure_ci_excl0),
        'wiring_share_at_least_two_thirds': bool(closure_ci_excl0 and share is not None and share >= 2 / 3),
        'null_shape_closure_under_5_and_ci_inside_pm10': bool(abs(clo['mean']) < 5 and clo['ci95'][0] > -10
                                                              and clo['ci95'][1] < 10)}
    criteria['support_criteria_all_met_this_model'] = bool(
        criteria['closure_at_least_10_and_ci_excludes_0'] and criteria['relative_reduction_at_least_25pct']
        and criteria['wiring_ci_excludes_0'] and criteria['wiring_share_at_least_two_thirds'])

    # ------------------------------------------------------------------ bootstrap over latent programs (descriptive)
    rng = np.random.default_rng(20261211)
    boot = {name: np.zeros(N_BOOT) for name in CONTRASTS}
    bgap = {a: np.zeros(N_BOOT) for a in ARMS}
    n_clusters = {}
    for s in seeds:
        res = {}
        for sp in ('iid', 'pair'):
            keys = [tuple(t['prog']) for t in tests[s][sp]]
            uniq = sorted(set(keys))
            ix = np.array([uniq.index(k) for k in keys])
            n_clusters[(s, sp)] = len(uniq)
            draw = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
            cnt = np.bincount(ix, minlength=len(uniq)).astype(float)
            for a in ARMS:
                ok = np.array([x['exact'] for x in runs[(a, s)]['ev'][sp]], float)
                sm = np.bincount(ix, weights=ok, minlength=len(uniq))
                res[(a, sp)] = sm[draw].sum(1) / cnt[draw].sum(1)
        g = {a: 100 * (res[(a, 'iid')] - res[(a, 'pair')]) for a in ARMS}
        for a in ARMS:
            bgap[a] += g[a] / len(seeds)
        for name, (hi, lo) in CONTRASTS.items():
            boot[name] += (g[hi] - g[lo]) / len(seeds)
    bootstrap = {'n_boot': N_BOOT, 'clusters_iid_per_seed': sorted({n_clusters[(s, 'iid')] for s in seeds}),
                 'clusters_pair_per_seed': sorted({n_clusters[(s, 'pair')] for s in seeds}),
                 'gap_pp_ci95': {a: [float(x) for x in np.percentile(bgap[a], [2.5, 97.5])] for a in ARMS},
                 'contrast_ci95': {n: [float(x) for x in np.percentile(v, [2.5, 97.5])] for n, v in boot.items()}}

    # ------------------------------------------------------------------ failure classes, sequence prior, revisits
    fail = {}
    for sp in SPLITS:
        for a in ARMS:
            cls, where = Counter(), Counter()
            n_fail = n_seqprior = n_wrongprim = n = 0
            for s in seeds:
                names = {nm: i for i, nm in enumerate(worlds[s]['prim_names'])}
                trained = {tuple(p) for p in worlds[s]['trained_pairs'][coverage]}
                for t, x in zip(tests[s][sp], runs[(a, s)]['ev'][sp]):
                    n += 1
                    if x['exact']:
                        continue
                    n_fail += 1
                    fe = x['first_error'] or {'cls': 'none_recorded', 'step': None}
                    cls[fe['cls']] += 1
                    n_wrongprim += any(e['cls'] == 'wrong_primitive' for e in x['errors'])
                    if sp in ('pair', 'pair_d2', 'depth_pair') and t['heldout_pos']:
                        h = t['heldout_pos'][0]
                        st = fe['step']
                        where['unlocated' if st is None else 'before junction' if st < h + 1 else
                              'at junction step' if st == h + 1 else 'after junction'] += 1
                        pp = pred_prims(x['gen_text'], names)
                        if len(pp) > h + 1 and pp[h] == t['prog'][h] and pp[h + 1] != t['prog'][h + 1] \
                                and (pp[h], pp[h + 1]) in trained:
                            n_seqprior += 1
            fail[f'{sp}.{a}'] = {'n_items': n, 'n_fail': n_fail, 'first_error_class': dict(cls.most_common()),
                                 'first_error_position': dict(where), 'n_fail_any_wrong_primitive': n_wrongprim,
                                 'n_fail_trained_successor_at_junction': n_seqprior}
    revisit = {}
    for sp in ('iid', 'pair'):
        for a in ARMS:
            ok = {True: [], False: []}
            chains = {True: set(), False: set()}
            for s in seeds:
                for t, x in zip(tests[s][sp], runs[(a, s)]['ev'][sp]):
                    rv = len(set(t['prog'])) < len(t['prog'])
                    ok[rv].append(x['exact'])
                    chains[rv].add((s, tuple(t['prog'])))
            revisit[f'{sp}.{a}'] = {('revisit' if k else 'no_revisit'): {
                'n_items': len(v), 'n_chains': len(chains[k]), 'acc': float(np.mean(v)) if v else None}
                for k, v in ok.items()}

    # ------------------------------------------------------------------ curves
    curves = {}
    for a in ARMS:
        for sp in SPLITS:
            by = defaultdict(list)
            for s in seeds:
                for x in runs[(a, s)]['summ']:
                    if x['split'] == sp:
                        by[x['step']].append(x['exact'])
            curves[f'{sp}.{a}'] = {int(k): float(np.mean(v)) for k, v in sorted(by.items())}

    # ------------------------------------------------------------------ write
    tag = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    name = os.path.splitext(os.path.basename(jobs_path))[0]
    out_dir = os.path.join(ROOT, 'analysis', 'results', f'{name}_{tag}')
    os.makedirs(out_dir)
    means = {sc: {f'{sp}.{a}': {'mean': float(np.mean(list(acc[sc][(a, sp)].values()))),
                                'sd': float(np.std(list(acc[sc][(a, sp)].values()), ddof=1)),
                                'min': float(min(acc[sc][(a, sp)].values())),
                                'max': float(max(acc[sc][(a, sp)].values()))}
                  for sp in SPLITS for a in ARMS} for sc in SCORES}
    summary = {'jobs': jobs_path, 'model': model, 'coverage': coverage, 'seeds': seeds, 'n_runs': len(runs),
               'problems': problems, 'notes': notes, 'config_keys_that_vary': dict(vary),
               'source_sha256': next(iter(runs.values()))['prov']['source_sha256'],
               'gate': gate, 'gate_passes_on_arm_means_95': gate_mean_ok, 'gate_passes_on_every_seed_95': gate_seed_ok,
               'split_accuracy': means, 'contrasts': con, 'criteria_exact': criteria, 'bootstrap_exact': bootstrap,
               'failure_classes': fail, 'revisit': revisit, 'curves_exact_mean_over_seeds': curves,
               'not_done': ['mixed logistic model with average marginal effects (statsmodels is not installed in '
                            '.venv; nothing is installed while queues depend on package parity)',
                            'continuous teacher-forced outcomes from eval .npz', 'probes/final.npz']}

    def dump(path, text):
        with open(path + '.tmp', 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(path + '.tmp', path)
    dump(os.path.join(out_dir, 'per_run.jsonl'), ''.join(json.dumps(r) + '\n' for r in per_run))
    dump(os.path.join(out_dir, 'summary.json'), json.dumps(summary, indent=1))

    # ------------------------------------------------------------------ report
    L = []
    P = L.append

    def fm(st):
        return (f"{st['mean']:+.2f} [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] p={st['signflip_p']:.3f} "
                f"(+{st['n_pos']}/-{st['n_neg']}/0:{st['n_zero']})")
    P(f'# {model}, {coverage}, main batch: {len(seeds)} seeds x {len(ARMS)} arms ({name})\n')
    P(f'Integrity problems: {problems or "none"}')
    for n_ in notes:
        P(f'Note: {n_}')
    P(f'Config keys that vary across runs: {dict(vary)}')
    P(f'tf/gen disagreements at the final eval, all runs: {sum(r["tf_gen_disagree"] for r in per_run)}; '
      f'outputs without an end token: {sum(r["n_not_eos"] for r in per_run)}\n')
    P('## Gate (exact match; atomic on the 27 composed primitives, and IID)\n')
    P('| Arm | atomic mean | atomic min seed | IID mean | IID min seed | atomic-only depth-1 gate failed on seeds |')
    P('|---|---|---|---|---|---|')
    for a in ARMS:
        g = gate[a]
        P(f"| {a} | {100 * g['atomic_composed']['mean']:.2f} | {100 * g['atomic_composed']['min_seed']:.2f} | "
          f"{100 * g['iid']['mean']:.2f} | {100 * g['iid']['min_seed']:.2f} | "
          f"{g['atomic_only_gate_failed_seeds'] or 'none'} |")
    P(f'\nGate at 95% on arm means: {"PASS" if gate_mean_ok else "FAIL"}; on every single seed: '
      f'{"PASS" if gate_seed_ok else "FAIL"}\n')
    P('## Per seed: IID, Pair and gap (exact match, %)\n')
    P('| Seed | ' + ' | '.join(f'{a} IID | {a} Pair | {a} gap' for a in ARMS) + ' |')
    P('|---|' + '---|' * (3 * len(ARMS)))
    for s in seeds:
        P(f'| {s} | ' + ' | '.join(f"{100 * R[(a, s)]['iid.exact']:.1f} | {100 * R[(a, s)]['pair.exact']:.1f} | "
                                   f"{R[(a, s)]['gap_pp']:+.1f}" for a in ARMS) + ' |')
    P('| mean | ' + ' | '.join(f"{col(a, 'iid.exact').mean():.1f} | {col(a, 'pair.exact').mean():.1f} | "
                               f"{col(a, 'gap_pp', 1).mean():+.1f}" for a in ARMS) + ' |')
    P('\n## Contrasts (percentage points; mean [95% t-interval over seeds], exact sign-flip p, seed signs)\n')
    P('| Contrast | exact program match | teacher-forced exact | execution match | program bootstrap 95% (exact) |')
    P('|---|---|---|---|---|')
    for nme in CONTRASTS:
        b = bootstrap['contrast_ci95'][nme]
        P(f"| {nme} | {fm(con['exact'][nme])} | {fm(con['exact_tf'][nme])} | {fm(con['exec_match'][nme])} | "
          f"[{b[0]:+.2f}, {b[1]:+.2f}] |")
    P('\nPer-seed differences (exact): ' + '; '.join(f"{n_}: {con['exact'][n_]['per_seed']}" for n_ in CONTRASTS))
    P('\n## Per-model criteria (exact match)\n')
    for k, v in criteria.items():
        P(f'- {k}: {v}')
    P('\n## All splits (exact match %, mean over seeds [min, max])\n')
    P('| Split | ' + ' | '.join(ARMS) + ' |')
    P('|---|' + '---|' * len(ARMS))
    for sp in SPLITS:
        P(f'| {sp} | ' + ' | '.join(
            f"{100 * means['exact'][f'{sp}.{a}']['mean']:.1f} [{100 * means['exact'][f'{sp}.{a}']['min']:.1f}, "
            f"{100 * means['exact'][f'{sp}.{a}']['max']:.1f}]" for a in ARMS) + ' |')
    for key, lab in ([('pair.heldout_pos0', 'pair, held-out pair at step 1>2'),
                      ('pair.heldout_pos1', 'pair, held-out pair at step 2>3'),
                      ('atomic_only.d2', 'atomic_only depth 2'), ('atomic_only.d3', 'atomic_only depth 3')]
                     + [(f'{sp}.d{d}', f'{sp} depth {d}') for sp in ('depth', 'depth_pair') for d in range(4, 9)]):
        P(f'| {lab} | ' + ' | '.join(f"{col(a, key).mean():.1f} [{col(a, key).min():.1f}, {col(a, key).max():.1f}]"
                                     for a in ARMS) + ' |')
    P('\n## Execution match % (mean over seeds)\n')
    P('| Split | ' + ' | '.join(ARMS) + ' |')
    P('|---|' + '---|' * len(ARMS))
    for sp in SPLITS:
        P(f'| {sp} | ' + ' | '.join(f"{100 * means['exec_match'][f'{sp}.{a}']['mean']:.1f}" for a in ARMS) + ' |')
    P('\n## First-error class of failed items, pooled over seeds\n')
    for sp in SPLITS:
        for a in ARMS:
            f_ = fail[f'{sp}.{a}']
            if f_['n_fail']:
                extra = ''
                if f_['first_error_position']:
                    extra = (f"; position {f_['first_error_position']}; trained successor of the previous primitive "
                             f"at the held-out junction: {f_['n_fail_trained_successor_at_junction']}")
                P(f"- {sp} {a}: {f_['n_fail']}/{f_['n_items']} failed; {f_['first_error_class']}{extra}")
    P('\n## Exploratory: chains that revisit a primitive (A>B>A)\n')
    for k, v in revisit.items():
        P(f'- {k}: ' + '; '.join(f"{kk}: {100 * vv['acc']:.1f}% of {vv['n_items']} items ({vv['n_chains']} chains)"
                                 if vv['acc'] is not None else f'{kk}: no items' for kk, vv in v.items()))
    P('\n## Exact match by eval step (mean over seeds, %)\n')
    steps = sorted(curves['iid.U'])
    P('| Split.arm | ' + ' | '.join(str(s_) for s_ in steps) + ' |')
    P('|---|' + '---|' * len(steps))
    for sp in ('atomic', 'iid', 'pair', 'pair_d2', 'atomic_only', 'depth', 'depth_pair'):
        for a in ARMS:
            P(f'| {sp}.{a} | ' + ' | '.join(f"{100 * curves[f'{sp}.{a}'].get(s_, float('nan')):.1f}"
                                            for s_ in steps) + ' |')
    P('\nTrain loss, last epoch mean, by arm (mean over seeds): ' + ', '.join(
        f"{a} {np.mean([R[(a, s)]['train_loss_last_epoch'] for s in seeds]):.4f}" for a in ARMS))
    P('\nNot done: ' + '; '.join(summary['not_done']))
    dump(os.path.join(out_dir, 'report.md'), '\n'.join(L) + '\n')
    print('\n'.join(L))
    print('\n' + out_dir)


if __name__ == '__main__':
    main()
