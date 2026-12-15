"""POST HOC checks on the Inkling comparison. Written 2026-12-15 AFTER the Inkling main results and the frozen
analysis/inkling_compare.py output were read. Nothing here was pre-specified; every number is exploratory and is
meant to test whether the readings of the frozen output survive obvious confounds. The frozen script is imported,
never modified.

    python analysis/inkling_posthoc.py <out_dir>

Checks:
  A  per-world contrasts (gap = IID - Pair, exact) and Pair accuracy for each model; Inkling minus EACH open model
     (not the mean). Open models trained on different n_composed (Qwen 2000, SmolLM3 1000, Gemma 500).
  B  Q1 and Q2 of the frozen script, Inkling minus each open model; plus Q2 on a bounded scale: greedy (argmax,
     correct prefix) error rate at the same output field, same items and same differences.
  C  concentration of Pair errors by held-out junction (prog[h], prog[h+1]).
  D  among generated Pair answers whose names are correct up to the held-out junction and wrong right after it:
     share whose wrong name is a trained successor of the junction's first primitive.
  E  generation-length cap (MAX_NEW_TOKENS) on the depth splits: share of answers that did not emit an end token,
     and share of 'stopped_early' first errors among those, per model, arm and depth.
  F  Inkling only, every split: decoded answers containing any word outside the program vocabulary (primitive and
     field names, return, x and the format symbols), as a check for visible reasoning text after the header.
Revision b (same day): records the frozen script's sha256 (the first output stored its path by mistake) and adds F.
  G  longest target program (in each model's own target tokens) on the depth splits, per model and arm, against the
     128-token generation limit.
  H  Inkling only: decoded answers containing a common English function word (this, is, the, ...), a narrower
     check for prose than F.
Revision c (same day): adds G and H, which were first computed inline and are cited in the write-up. A-F unchanged.
Revision a's source was overwritten by revision b; it differed only in lacking F and storing the path.
"""
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inkling_compare as ic  # noqa: E402  (frozen; imported read-only)

MODELS = {'Inkling': ic.INK, **ic.OPEN}
SEEDS = range(8)


def atomic_write(path, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def rows(att, sp):
    return ic.lines(os.path.join(ic.final_dir(att), sp + '.jsonl'))


def acc(att, sp):
    r = rows(att, sp)
    return 100 * sum(x['exact'] for x in r) / len(r)


# ---------- A: contrasts per model, per world
def check_a():
    per = {}
    for m, mid in MODELS.items():
        per[m] = defaultdict(dict)
        for s in SEEDS:
            for a in ic.ARMS:
                att = ic.attempt(mid, 'main', a, s)
                per[m][s][a] = {'iid': acc(att, 'iid'), 'pair': acc(att, 'pair')}
    con = {'closure': ('X', 'U'), 'wiring': ('X', 'L'), 'vocabulary': ('L', 'U'), 'brevity': ('P', 'U')}
    out = {'pair_acc': {}, 'gap': {}, 'contrast': {}, 'inkling_minus': {}}
    for m in MODELS:
        out['pair_acc'][m] = {a: ic.seed_stats([per[m][s][a]['pair'] for s in SEEDS]) for a in ic.ARMS}
        gap = {a: [per[m][s][a]['iid'] - per[m][s][a]['pair'] for s in SEEDS] for a in ic.ARMS}
        out['gap'][m] = {a: ic.seed_stats(gap[a]) for a in ic.ARMS}
        out['contrast'][m] = {c: [gap[x][i] - gap[y][i] for i in range(8)] for c, (x, y) in con.items()}
    for m in ic.OPEN:
        out['inkling_minus'][m] = {
            **{f'contrast_{c}': ic.seed_stats([a - b for a, b in zip(out['contrast']['Inkling'][c],
                                                                       out['contrast'][m][c])]) for c in con},
            **{f'pair_acc_{a}': ic.seed_stats([per['Inkling'][s][a]['pair'] - per[m][s][a]['pair'] for s in SEEDS])
               for a in ic.ARMS}}
    out['contrast'] = {m: {c: ic.seed_stats(v) for c, v in d.items()} for m, d in out['contrast'].items()}
    return out


# ---------- B: Q1/Q2 per model, plus Q2 as greedy error rate
def field_err(model, seed):
    """X-minus-L difference of (greedy error rate at the output field at first use as predecessor, atomic-only
    first) minus (same at ordinary held-out pairs at position 0). Items exactly as the frozen measures()."""
    data = {sp: ic.test(seed, sp) for sp in ('atomic_only', 'pair')}
    res = {}
    for a in 'LX':
        att = ic.attempt(model, 'main', a, seed)
        e = defaultdict(list)
        for sp in ('pair', 'atomic_only'):
            z = ic.load(att, sp)
            for j, t in enumerate(data[sp]):
                if sp == 'atomic_only' and t['atomic_pos'] != [0]:
                    continue
                if sp == 'pair' and t['heldout_pos'] != [0]:
                    continue
                e[sp].append(int(not ic.word(z, j, 7 if a == 'L' else 13)['greedy']))
        res[a] = {sp: 100 * sum(v) / len(v) for sp, v in e.items()} | {'n': {sp: len(v) for sp, v in e.items()}}
        res[a]['gap_pp'] = res[a]['atomic_only'] - res[a]['pair']
    return res


def check_b():
    vals = {m: {'q1': [], 'q2': [], 'q2_err_pp': [], 'q2_err_parts': []} for m in MODELS}
    for m, mid in MODELS.items():
        for s in SEEDS:
            o, _ = ic.measures(mid, 'main', s)
            fe = field_err(mid, s)
            vals[m]['q1'].append(o['name_wrong_gap_pp_PU'])
            vals[m]['q2'].append(o['field_gap_XL'])
            vals[m]['q2_err_pp'].append(fe['X']['gap_pp'] - fe['L']['gap_pp'])
            vals[m]['q2_err_parts'].append(fe)
    out = {'per_model': {m: {k: ic.seed_stats(v[k]) for k in ('q1', 'q2', 'q2_err_pp')} for m, v in vals.items()},
           'q2_err_parts': {m: v['q2_err_parts'] for m, v in vals.items()},
           'inkling_minus': {}}
    for m in ic.OPEN:
        out['inkling_minus'][m] = {k: ic.seed_stats([a - b for a, b in zip(vals['Inkling'][k], vals[m][k])])
                                   for k in ('q1', 'q2', 'q2_err_pp')}
    return out


# ---------- C and D: junction concentration, trained-successor substitutions
def names_in(text, prim):
    return [w for w in text.replace('(', ' ').replace(')', ' ').replace('|', ' ').replace(';', ' ').split()
            if w in prim]


def check_cd():
    conc, succ = {}, {}
    for m, mid in MODELS.items():
        conc[m], succ[m] = {}, {}
        for a in ic.ARMS:
            junction_acc, sub = [], Counter()
            for s in SEEDS:
                w = json.load(open(os.path.join(ic.ROOT, 'data', 'exp1', f'seed{s}', 'world.json'), encoding='utf-8'))
                prim = w['prim_names']
                pidx = {n: i for i, n in enumerate(prim)}
                trained = {tuple(p) for p in w['trained_pairs']['k2']}
                test = ic.test(s, 'pair')
                r = rows(ic.attempt(mid, 'main', a, s), 'pair')
                byj = defaultdict(list)
                for t, x in zip(test, r):
                    assert t['id'] == x['id']
                    h = t['heldout_pos'][0]
                    byj[(t['prog'][h], t['prog'][h + 1])].append(x['exact'])
                    if x['exact'] or not x.get('gen_text'):
                        continue
                    got = names_in(x['gen_text'], pidx)
                    want = [prim[i] for i in t['prog']]
                    if got[:h + 1] != want[:h + 1]:
                        sub['prefix_wrong'] += 1
                        continue
                    if len(got) <= h + 1:
                        sub['stopped_at_junction'] += 1
                        continue
                    if got[h + 1] == want[h + 1]:
                        sub['junction_name_right_other_error'] += 1
                        continue
                    sub['trained_successor' if (t['prog'][h], pidx[got[h + 1]]) in trained else
                        'untrained_name'] += 1
                junction_acc += [100 * sum(v) / len(v) for v in byj.values()]
            n = len(junction_acc)
            conc[m][a] = {'n_junctions': n,
                          'share_junctions_0pct': sum(v == 0 for v in junction_acc) / n,
                          'share_junctions_100pct': sum(v == 100 for v in junction_acc) / n,
                          'share_junctions_between': sum(0 < v < 100 for v in junction_acc) / n,
                          'items_per_junction_mean': None}
            jn = sub['trained_successor'] + sub['untrained_name']
            succ[m][a] = dict(sub) | {'trained_successor_share_of_wrong_junction_names':
                                      (sub['trained_successor'] / jn) if jn else None}
    return conc, succ


# ---------- E: length cap on depth splits
def check_e():
    out = {}
    for m, mid in MODELS.items():
        out[m] = {}
        for a in ic.ARMS:
            for sp in ('depth', 'depth_pair'):
                c = defaultdict(Counter)
                for s in SEEDS:
                    for x in rows(ic.attempt(mid, 'main', a, s), sp):
                        d = x['depth']
                        c[d]['n'] += 1
                        c[d]['no_eos'] += int(not x.get('hit_eos', True))
                        c[d]['at_cap'] += int(x.get('n_gen_tokens', 0) >= 128)
                        fe = x.get('first_error') or {}
                        if fe.get('cls') == 'wrong_length':
                            c[d]['wrong_length'] += 1
                            c[d]['wrong_length_no_eos'] += int(not x.get('hit_eos', True))
                        c[d]['max_gen'] = max(c[d]['max_gen'], x.get('n_gen_tokens', 0))
                out[m][f'{a}.{sp}'] = {d: dict(v) for d, v in sorted(c.items())}
    return out


def check_f():
    sym = {'(', ')', ':', ';', '.', '@', 'x', '|', 'return'}
    out = {}
    for a in ic.ARMS:
        c = Counter()
        examples = []
        for s in SEEDS:
            w = json.load(open(os.path.join(ic.ROOT, 'data', 'exp1', f'seed{s}', 'world.json'), encoding='utf-8'))
            vocab = set(w['prim_names']) | set(w['in_fields']) | set(w['out_fields']) | {w['shared_in'],
                                                                                         w['shared_out']} | sym
            att = ic.attempt(ic.INK, 'main', a, s)
            for sp in ic.lines.__globals__['os'].listdir(ic.final_dir(att)):
                if not sp.endswith('.jsonl'):
                    continue
                for x in ic.lines(os.path.join(ic.final_dir(att), sp)):
                    text = x.get('gen_text') or ''
                    for ch in '():;.@|':
                        text = text.replace(ch, f' {ch} ')
                    foreign = [t for t in text.split() if t not in vocab]
                    c['n'] += 1
                    c['gen_source_' + str(x.get('gen_source'))] += 1
                    if foreign:
                        c['with_foreign_words'] += 1
                        if len(examples) < 5:
                            examples.append({'seed': s, 'split': sp, 'id': x['id'], 'foreign': foreign[:10]})
        out[a] = dict(c) | {'examples': examples}
    return out


def check_g():
    out = {}
    for m, mid in MODELS.items():
        out[m] = {}
        for a in ic.ARMS:
            for sp in ('depth', 'depth_pair'):
                lengths = []
                for s in SEEDS:
                    with ic.np.load(os.path.join(ic.final_dir(ic.attempt(mid, 'main', a, s)), sp + '.npz'),
                                    allow_pickle=False) as z:
                        lengths += ic.np.diff(z['item_offsets']).tolist()
                out[m][f'{a}.{sp}'] = {'n': len(lengths), 'max_target_tokens': max(lengths),
                                       'n_over_128': sum(x > 128 for x in lengths)}
    return out


def check_h():
    stop = {'This', 'this', 'is', 'the', 'The', 'I', 'we', 'We', 'to', 'of', 'a', 'and', 'Here', 'here', 'Let',
            'let', 'me'}
    n, hits = 0, []
    for a in ic.ARMS:
        for s in SEEDS:
            att = ic.attempt(ic.INK, 'main', a, s)
            for sp in sorted(os.listdir(ic.final_dir(att))):
                if not sp.endswith('.jsonl'):
                    continue
                for x in ic.lines(os.path.join(ic.final_dir(att), sp)):
                    n += 1
                    words = (x.get('gen_text') or '').replace('(', ' ').replace(')', ' ').split()
                    if any(w in stop for w in words):
                        hits.append({'arm': a, 'seed': s, 'split': sp, 'id': x['id'], 'gen_text': x['gen_text']})
    return {'n_answers': n, 'n_with_function_words': len(hits), 'hits': hits}


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=False)
    import hashlib
    res = {'note': __doc__,
           'frozen_script_sha256': hashlib.sha256(open(ic.__file__, 'rb').read()).hexdigest()}
    res['F'] = check_f()
    res['G'] = check_g()
    res['H'] = check_h()
    res['A'] = check_a()
    res['C'], res['D'] = check_cd()
    res['E'] = check_e()
    res['B'] = check_b()
    atomic_write(os.path.join(out_dir, 'posthoc.json'), res)
    print('wrote', out_dir)


if __name__ == '__main__':
    main()
