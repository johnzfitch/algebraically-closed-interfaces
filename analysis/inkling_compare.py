"""Inkling 2 Mini: the comparisons fixed in analysis/INKLING_QUESTIONS.md and analysis/INKLING_OUTCOMES.md.
Written 2026-12-12 before any Inkling main score was read. Exploratory; PLAN.md's rule is applied by
analysis/analyze_main.py, unchanged.

    python analysis/inkling_compare.py reproduce <out_dir>   open models only; must match the audit's
                                                              architecture summary (checked, exits 1 if not)
    python analysis/inkling_compare.py calib <out_dir>       Inkling calibration runs, atomic and IID ONLY:
                                                              file layout, header and name/field extraction
    python analysis/inkling_compare.py main <out_dir>        Inkling main runs plus the open models

Measures (token positions follow analysis/audit_20261212/architecture.py exactly):
  Q1  name_wrong_gap_pp_PU: P-minus-U difference in next-name error gap (Pair held-out junction minus both IID
      junctions), correct prefix, argmax over every subtoken of the name; points.
  Q2  field_gap_XL: X-minus-L difference in (loss on the first primitive's output field at its first use as a
      predecessor, atomic-only first, minus its standalone atomic return) minus the same at ordinary held-out
      pairs at position 0; nats. Also the depth-3-only version.
  Q3  depth: exact match by depth 4..8 per arm, and first-error classes (stopped early, ran long, wrong
      primitive, field or wiring, unparseable, other) on the depth split.
  For Q1 and Q2: Inkling's per-world value minus the mean of the three open pretrained models in that world;
  mean, 95% t-interval, sign counts and exact sign-flip p over the 8 worlds.
  Populations (PLAN): every item, and items whose generated answer opens with the trained message header (no
  visible reasoning text). The header is the first two target tokens, identical for every item.
Never reads a split it is not asked for: calib mode opens only atomic and iid files.
"""
import csv, glob, itertools, json, math, os, sys, tempfile
from collections import Counter, defaultdict
from statistics import mean, stdev

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OPEN = {'Qwen': 'qwen3.5-2b-base', 'Gemma': 'gemma-4-e2b', 'SmolLM3': 'smollm3-3b-base'}
INK = 'inkling-2-mini'
ARMS = 'ULXP'
FIELD_CLASSES = ('wrong_in_field', 'wrong_own_out_field', 'wrong_prev_out_trained_pred', 'wrong_prev_out_own',
                 'wrong_prev_out_other', 'wrong_return_field', 'wrong_reference')
AUDIT_SUMMARY = os.path.join(ROOT, 'scratch', 'report_audit_20261212', 'architecture_20261212T040342166335Z',
                             'summary.csv')


def lines(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def attempt(model, phase, arm, seed):
    c = [p for p in glob.glob(os.path.join(ROOT, 'runs', 'exp1', phase, model, 'k2', arm, f'seed{seed}', 'attempt_*'))
         if os.path.exists(os.path.join(p, 'done.json'))]
    assert len(c) == 1, (model, phase, arm, seed, c)
    return c[0]


def final_dir(att):
    return os.path.join(att, 'eval', f"step_{json.load(open(os.path.join(att, 'done.json')))['steps']:06d}")


def load(att, sp):
    with np.load(os.path.join(final_dir(att), sp + '.npz'), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def word(z, row, idx):
    u, v = z['item_offsets'][row:row + 2]
    ix = np.flatnonzero(z['word_index'][u:v] == idx) + u
    assert len(ix) > 0 and (np.diff(ix) == 1).all(), (row, idx)
    return dict(ids=z['target_ids'][ix].tolist(), loss=-sum(z['target_logprob'][ix].tolist()),
                greedy=bool(np.array_equal(z['argmax_ids'][ix], z['target_ids'][ix])))


def namepos(a, h):
    return 2 * h if a == 'P' else 9 * h if a == 'L' else 9 * h - 2


def test(seed, sp):
    return lines(os.path.join(ROOT, 'data', 'exp1', f'seed{seed}', 'k2', f'test_{sp}.jsonl'))


def measures(model, phase, seed, keep=None):
    """Per-arm Q1/Q2 quantities for one world, following architecture.py. keep: per (arm, split) set of item rows
    to include (population filter); None keeps all."""
    data = {sp: test(seed, sp) for sp in ('atomic', 'atomic_only', 'iid', 'pair')}
    arm_scores = {}
    for a in ARMS:
        att = attempt(model, phase, a, seed)
        L = defaultdict(list)
        if a in 'ULX':
            basic = load(att, 'atomic')
            where = 7 if a == 'L' else 10
            single = {(x['prog'][0], x['phr'][0]): word(basic, i, where) for i, x in enumerate(data['atomic'])}
        for sp in ('iid', 'pair', 'atomic_only'):
            if sp == 'atomic_only' and a == 'P':
                continue
            z = load(att, sp)
            for j, t in enumerate(data[sp]):
                if sp == 'atomic_only' and t['atomic_pos'] != [0]:
                    continue
                if keep is not None and j not in keep[(a, sp)]:
                    continue
                pos = (1, 2) if sp == 'iid' else (t['heldout_pos'][0] + 1,) if sp == 'pair' else (1,)
                for h in pos:
                    u = word(z, j, namepos(a, h))
                    L[sp + '_name_wrong'].append(int(not u['greedy']))
                if a == 'P' or sp == 'iid' or (sp == 'pair' and t['heldout_pos'] != [0]):
                    continue
                ref = single[t['prog'][0], t['phr'][0]]
                fld = word(z, j, 7 if a == 'L' else 13)
                assert fld['ids'] == ref['ids']
                L[sp + '_transfer'].append(fld['loss'] - ref['loss'])
                if t['depth'] == 3:
                    L[sp + '_transfer_d3'].append(fld['loss'] - ref['loss'])
        s = {k: mean(v) for k, v in L.items() if v}
        s['n'] = {k: len(v) for k, v in L.items()}
        s['name_wrong_gap_pp'] = 100 * (s['pair_name_wrong'] - s['iid_name_wrong'])
        if a != 'P':
            s['field_gap'] = s['atomic_only_transfer'] - s['pair_transfer']
            s['field_gap_d3'] = s['atomic_only_transfer_d3'] - s['pair_transfer_d3']
        arm_scores[a] = s
    out = {'name_wrong_gap_pp_PU': arm_scores['P']['name_wrong_gap_pp'] - arm_scores['U']['name_wrong_gap_pp'],
           'field_gap_XL': arm_scores['X']['field_gap'] - arm_scores['L']['field_gap'],
           'field_gap_d3_XL': arm_scores['X']['field_gap_d3'] - arm_scores['L']['field_gap_d3']}
    return out, arm_scores


def seed_stats(x):
    x = list(map(float, x))
    m, sd = mean(x), stdev(x)
    h = stats.t.ppf(0.975, len(x) - 1) * sd / math.sqrt(len(x))
    obs = abs(sum(x))
    flips = [abs(sum(s * v for s, v in zip(signs, x))) for signs in itertools.product((1, -1), repeat=len(x))]
    p = sum(f >= obs - 1e-12 for f in flips) / len(flips)
    return dict(per_seed=x, mean=m, sd=sd, ci95=[m - h, m + h], n_pos=sum(v > 0 for v in x),
                n_neg=sum(v < 0 for v in x), n_zero=sum(v == 0 for v in x), signflip_p=p)


def header_keep(att, sp):
    """Rows whose generated answer opens with the trained header (first two target tokens)."""
    z = load(att, sp)
    o, go, g, tid = z['item_offsets'], z['gen_offsets'], z['gen_ids'], z['target_ids']
    keep = set()
    for i in range(len(o) - 1):
        hdr = tid[o[i]:o[i] + 2].tolist()
        if g[go[i]:min(go[i] + 2, go[i + 1])].tolist() == hdr:
            keep.add(i)
    return keep, len(o) - 1


def depth_table(model, phase, seed, a, keep=None):
    rows = lines(os.path.join(final_dir(attempt(model, phase, a, seed)), 'depth.jsonl'))
    by = defaultdict(lambda: Counter())
    for i, r in enumerate(rows):
        if keep is not None and i not in keep:
            continue
        c = by[r['depth']]
        c['n'] += 1
        c['exact'] += bool(r['exact'])
        if not r['exact']:
            fe = r['first_error'] or {}
            cls = fe.get('cls')
            if cls == 'wrong_length':
                k = 'stopped_early' if str(fe.get('detail', '')).split(' ')[0].isdigit() and \
                    int(str(fe['detail']).split(' ')[0]) < r['depth'] else 'ran_long'
            elif cls in ('wrong_primitive', 'wrong_order'):
                k = 'wrong_primitive'
            elif cls in FIELD_CLASSES:
                k = 'field_or_wiring'
            elif cls == 'unparseable':
                k = 'unparseable'
            else:
                k = 'other'
            c[k] += 1
    return {d: dict(c) for d, c in sorted(by.items())}


def write(out_dir, name, obj):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    assert not os.path.exists(p), p
    fd, tmp = tempfile.mkstemp(dir=out_dir)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, p)


def mode_reproduce(out_dir):
    ref = {(r['model'], r['metric']): float(r['mean']) for r in csv.DictReader(open(AUDIT_SUMMARY, encoding='utf-8'))}
    res, bad = {}, []
    for lab, m in OPEN.items():
        per = defaultdict(list)
        for s in range(8):
            out, _ = measures(m, 'main', s)
            for k, v in out.items():
                per[k].append(v)
        res[lab] = {k: seed_stats(v) for k, v in per.items()}
        for k in per:
            r = ref[(lab, k)]
            if not math.isclose(res[lab][k]['mean'], r, rel_tol=1e-9, abs_tol=1e-12):
                bad.append((lab, k, res[lab][k]['mean'], r))
    write(out_dir, 'reproduce.json', {'results': res, 'mismatches': bad})
    print('mismatches with the audit summary:', bad or 'none')
    return 1 if bad else 0


def mode_calib(out_dir):
    """Atomic and IID only, on the 12 n2000 calibration runs: header population, and that the name (IID) and
    standalone-field (atomic) extraction works on Inkling's layout and gives the same token ids as Qwen's world."""
    rep = []
    for s in (901, 902, 903):
        data = {sp: test(s, sp) for sp in ('atomic', 'iid')}
        for a in ARMS:
            att = attempt(INK, 'calib_n2000', a, s)
            row = {'seed': s, 'arm': a}
            for sp in ('atomic', 'iid'):
                keep, n = header_keep(att, sp)
                row[f'{sp}_with_header'] = f'{len(keep)}/{n}'
            z = load(att, 'iid')
            wrong = [int(not word(z, j, namepos(a, h))['greedy']) for j in range(len(data['iid'])) for h in (1, 2)]
            row['iid_name_positions'] = len(wrong)
            if a in 'ULX':
                b = load(att, 'atomic')
                row['atomic_fields'] = sum(1 for i in range(len(data['atomic'])) if word(b, i, 7 if a == 'L' else 10))
            rep.append(row)
            print(row)
    write(out_dir, 'calib_dryrun.json', rep)
    return 0


def mode_main(out_dir):
    res = {}
    open_vals = defaultdict(lambda: defaultdict(list))
    for lab, m in OPEN.items():
        for s in range(8):
            out, _ = measures(m, 'main', s)
            for k, v in out.items():
                open_vals[k][s].append(v)
    for pop in ('all', 'header'):
        ink, arms_all, pops = defaultdict(list), {}, {}
        for s in range(8):
            keep = None
            if pop == 'header':
                keep = {}
                for a in ARMS:
                    att = attempt(INK, 'main', a, s)
                    for sp in ('iid', 'pair', 'atomic_only'):
                        keep[(a, sp)], n = header_keep(att, sp)
                        pops[f'{a} seed{s} {sp}'] = f'{len(keep[(a, sp)])}/{n}'
            out, arms = measures(INK, 'main', s, keep)
            arms_all[s] = arms
            for k, v in out.items():
                ink[k].append(v)
        r = {'inkling': {k: seed_stats(v) for k, v in ink.items()},
             'inkling_minus_open_mean': {k: seed_stats([ink[k][s] - mean(open_vals[k][s]) for s in range(8)])
                                         for k in ink},
             'open_mean': {k: seed_stats([mean(open_vals[k][s]) for s in range(8)]) for k in ink},
             'per_arm': arms_all}
        if pop == 'header':
            r['population_sizes'] = pops
        res[pop] = r
    depth = {lab: {a: [depth_table(m, 'main', s, a) for s in range(8)] for a in ARMS}
             for lab, m in [*OPEN.items(), ('Inkling', INK)]}
    write(out_dir, 'inkling_compare.json', {'q1_q2': res, 'q3_depth': depth})
    for pop in res:
        for k, v in res[pop]['inkling_minus_open_mean'].items():
            print(pop, k, 'Inkling minus open mean', round(v['mean'], 4), [round(c, 4) for c in v['ci95']],
                  f"{v['n_pos']}+/{v['n_neg']}-", 'p', v['signflip_p'])
    return 0


if __name__ == '__main__':
    mode, out = sys.argv[1], sys.argv[2]
    sys.exit({'reproduce': mode_reproduce, 'calib': mode_calib, 'main': mode_main}[mode](out))
