"""Exploratory (post hoc): hidden-state probes from probes/final.npz of ONE model's main runs. Read-only.

Per run: 100 IID + 100 Pair items, final step only, 25 layers, positions that predict the first token of a name.
Sample sizes are small (per run: 200 IID later-step primitive positions, 100 held-out and 100 trained junction
positions in Pair items), so results are per-arm means over 8 seeds with a shuffled-label control.

  A. next-primitive decoder (27 classes): PCA-64 + logistic regression trained on the IID items' later-step
     primitive positions (every junction trained), tested on the Pair items' held-out junction positions.
     A decoder that leans on the previous primitive must be wrong there (the true next one is not a trained
     successor), so success means the description-driven identity of the next primitive is linearly present.
     Also reported: 5-fold accuracy inside IID (grouped by item), and how often the decoder's wrong answer at a
     held-out junction is a trained successor of the previous primitive.
  B. novelty probe (2 classes): held-out vs trained junction positions inside the Pair items, 5-fold grouped by
     held-out pair so no (prev, next) pair is in both train and test.
"""
import json, os, sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(), PCA(64, random_state=0), LogisticRegression(C=1.0, max_iter=2000))


def main():
    jobs = json.load(open(sys.argv[1], encoding='utf-8'))
    out = sys.argv[2]
    res = []
    rng = np.random.default_rng(0)
    only_arm = sys.argv[3] if len(sys.argv) > 3 else None       # optional: one arm per process
    layers = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None
    for j in jobs:
        a = j['args']
        if only_arm and a['arm'] != only_arm:
            continue
        arm, seed, cov = a['arm'], a['seed'], a['coverage']
        att = finished_attempt(run_dir(j))
        sd = os.path.join(ROOT, 'data', 'exp1', f'seed{seed}')
        world = json.load(open(os.path.join(sd, 'world.json'), encoding='utf-8'))
        pname = {n: i for i, n in enumerate(world['prim_names'])}
        trained = {tuple(p) for p in world['trained_pairs'][cov]}
        tests = {sp: {t['id']: t for t in map(json.loads, open(os.path.join(sd, cov, f'test_{sp}.jsonl'),
                                                                encoding='utf-8'))} for sp in ('iid', 'pair')}
        # final eval step from the run's own config (was hard-coded to Qwen's step_000800; edited 2026-12-12
        # before any Gemma, SmolLM3 or scratch score was read)
        final = json.load(open(os.path.join(att, 'config.json'), encoding='utf-8'))['stop_at']
        ev = {x['id']: x for x in map(json.loads, open(os.path.join(att, 'eval', f'step_{final:06d}', 'pair.jsonl'),
                                                       encoding='utf-8'))}
        z = np.load(os.path.join(att, 'probes', 'final.npz'))
        H, off, widx, ids = z['hidden'], z['offsets'], z['word_index'], z['ids']
        meta = []          # (row, split, item, step i, prev, tgt, heldout junction, model wrote this step right)
        for k, iid_ in enumerate(ids):
            sp = 'iid' if iid_.startswith('iid') else 'pair'
            t = tests[sp][str(iid_)]
            words = t['targets'][arm].split()
            prim_w = [w for w, wd in enumerate(words) if wd in pname]
            for r in range(off[k], off[k + 1]):
                w = int(widx[r])
                if w in prim_w:
                    i = prim_w.index(w)
                    if i == 0:
                        continue
                    ho = sp == 'pair' and t['heldout_pos'][0] == i - 1
                    ok = True
                    if sp == 'pair':
                        g = [pname[tk] for tk in ev[str(iid_)]['gen_text'].split() if tk in pname]
                        ok = len(g) > i and g[i] == t['prog'][i]
                    meta.append((r, sp, k, i, t['prog'][i - 1], t['prog'][i], ho, ok))
        rows = np.array([m[0] for m in meta])
        spl = np.array([m[1] for m in meta]); item = np.array([m[2] for m in meta])
        prev = np.array([m[4] for m in meta]); tgt = np.array([m[5] for m in meta])
        ho = np.array([m[6] for m in meta]); ok = np.array([m[7] for m in meta])
        is_iid = spl == 'iid'
        is_pair = spl == 'pair'
        succ = {p: {b for (x, b) in trained if x == p} for p in range(30)}
        for layer in (layers or range(H.shape[1])):
            X = H[rows, layer].astype(np.float64)
            r = {'arm': arm, 'seed': seed, 'layer': layer, 'n_iid_pos': int(is_iid.sum()), 'n_heldout': int(ho.sum()),
                 'n_heldout_model_wrong': int((ho & ~ok).sum())}
            # A: IID-trained next-primitive decoder
            cv = []
            for tr, te in GroupKFold(5).split(X[is_iid], tgt[is_iid], item[is_iid]):
                m = clf().fit(X[is_iid][tr], tgt[is_iid][tr])
                cv.append((m.predict(X[is_iid][te]) == tgt[is_iid][te]).mean())
            r['A_iid_cv'] = float(np.mean(cv))
            m = clf().fit(X[is_iid], tgt[is_iid])
            ph = m.predict(X[ho])
            r['A_heldout'] = float((ph == tgt[ho]).mean())
            wrong = ph != tgt[ho]
            r['A_heldout_wrong_is_trained_succ'] = float(np.mean([p_ in succ[q] for p_, q in zip(ph[wrong], prev[ho][wrong])])) \
                if wrong.any() else float('nan')
            mw = ho & ~ok
            r['A_heldout_when_model_wrong'] = float((m.predict(X[mw]) == tgt[mw]).mean()) if mw.any() else float('nan')
            r['A_heldout_when_model_right'] = float((m.predict(X[ho & ok]) == tgt[ho & ok]).mean()) if (ho & ok).any() else float('nan')
            tj = is_pair & ~ho
            r['A_pair_trained_junction'] = float((m.predict(X[tj]) == tgt[tj]).mean())
            ysh = rng.permutation(tgt[is_iid])
            r['A_shuffled_heldout'] = float((clf().fit(X[is_iid], ysh).predict(X[ho]) == tgt[ho]).mean())
            # B: novelty probe inside Pair items, grouped by item (each item has one of each)
            Xp, yp, gp = X[is_pair], ho[is_pair].astype(int), item[is_pair]
            accs, sh = [], []
            for tr, te in GroupKFold(5).split(Xp, yp, gp):
                accs.append((clf().fit(Xp[tr], yp[tr]).predict(Xp[te]) == yp[te]).mean())
                ys = rng.permutation(yp[tr])
                sh.append((clf().fit(Xp[tr], ys).predict(Xp[te]) == yp[te]).mean())
            r['B_novelty_cv'] = float(np.mean(accs)); r['B_shuffled'] = float(np.mean(sh))
            res.append(r)
        print(arm, seed, 'done', flush=True)
        with open(out + '.tmp', 'w', encoding='utf-8') as f:
            for r in res:
                f.write(json.dumps(r) + '\n')
        os.replace(out + '.tmp', out)


if __name__ == '__main__':
    main()
