"""Exploratory (post hoc) raw-data pass, step 1: one table of primitive-name positions for ONE model's main runs.

    python analysis/explore_build.py configs/jobs/main_qwen_gc.json <out_dir>

Read-only on runs/. For every run, eval step, split and item it joins the saved teacher-forced arrays
(eval/step_*/<split>.npz: target log-prob, entropy, top-20 ids and log-probs) and the generated text
(<split>.jsonl) to the test item and world.json. No model or tokenizer is loaded: top-20 token ids are decoded
through the first sub-token of every name, read off the saved target_ids / word_index (first sub-tokens are
unique per name, asserted here).

Writes <out_dir>/steps_<arm>_seed<S>.npz (one row per primitive position) and items_<arm>_seed<S>.jsonl
(one row per item and eval step: generated primitive sequence, exact, lengths).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402

SPLITS = ['atomic', 'iid', 'pair', 'pair_d2', 'atomic_only', 'depth', 'depth_pair']


def jl(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def main():
    jobs = json.load(open(sys.argv[1], encoding='utf-8'))
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for j in jobs:
        a = j['args']
        arm, seed, cov = a['arm'], a['seed'], a['coverage']
        outp = os.path.join(out_dir, f'steps_{arm}_seed{seed}.npz')
        if os.path.exists(outp):
            continue
        att = finished_attempt(run_dir(j))
        cfg = json.load(open(os.path.join(att, 'config.json'), encoding='utf-8'))
        eos = cfg['backend']['eos_id']
        sd = os.path.join(ROOT, 'data', 'exp1', f'seed{seed}')
        world = json.load(open(os.path.join(sd, 'world.json'), encoding='utf-8'))
        pname = {n: i for i, n in enumerate(world['prim_names'])}
        trained = {tuple(p) for p in world['trained_pairs'][cov]}
        succ = {p: sorted(b for (x, b) in trained if x == p) for p in range(30)}
        tests = {sp: jl(os.path.join(sd, cov, f'test_{sp}.jsonl')) for sp in SPLITS}

        # first sub-token id of every word, from the final-step arrays of every split
        first_tok, tok_word = {}, {}
        z_final = {sp: np.load(os.path.join(att, 'eval', f'step_{cfg["stop_at"]:06d}', f'{sp}.npz')) for sp in SPLITS}
        for sp in SPLITS:
            z = z_final[sp]
            ids, widx, off = z['target_ids'], z['word_index'], z['item_offsets']
            for k, t in enumerate(tests[sp]):
                words = t['targets'][arm].split()
                s, e = off[k], off[k + 1]
                w = widx[s:e]
                starts = np.flatnonzero(np.r_[True, w[1:] != w[:-1]] & (w >= 0))
                for p in starts:
                    wd = words[w[p]]
                    tid = int(ids[s + p])
                    assert first_tok.setdefault(wd, tid) == tid, (wd, tid)
                    assert tok_word.setdefault(tid, wd) == wd, ('first sub-token shared', wd, tok_word[tid])
        prim_tok = {first_tok[n]: i for n, i in pname.items() if n in first_tok}
        assert len(prim_tok) == 30, len(prim_tok)
        ret_tok = first_tok.get('return')
        max_tok = max(max(prim_tok), eos, ret_tok or 0) + 1
        tok2prim = np.full(max_tok + 1, -1, np.int32)
        for t_, i_ in prim_tok.items():
            tok2prim[t_] = i_

        rows = []
        items_out = []
        for step in cfg['eval_steps']:
            for sp in SPLITS:
                d = os.path.join(att, 'eval', f'step_{step:06d}')
                z = np.load(os.path.join(d, f'{sp}.npz'))
                ev = jl(os.path.join(d, f'{sp}.jsonl'))
                ids, widx, off = z['target_ids'], z['word_index'], z['item_offsets']
                lp, ent, tki, tkl = z['target_logprob'], z['entropy'], z['topk_ids'], z['topk_logprobs']
                for k, (t, x) in enumerate(zip(tests[sp], ev)):
                    assert t['id'] == x['id']
                    words = t['targets'][arm].split()
                    prog = t['prog']
                    s, e = off[k], off[k + 1]
                    w = widx[s:e]
                    starts = np.flatnonzero(np.r_[True, w[1:] != w[:-1]] & (w >= 0))
                    ppos = [p for p in starts if words[w[p]] in pname]
                    assert [pname[words[w[p]]] for p in ppos] == prog
                    gen = [pname[tk] for tk in x['gen_text'].split() if tk in pname]
                    items_out.append({'step': step, 'split': sp, 'k': k, 'id': t['id'], 'exact': x['exact'],
                                      'exec_match': x['exec_match'], 'gen': gen, 'prog': prog, 'phr': t['phr'],
                                      'heldout_pos': t['heldout_pos'], 'atomic_pos': t['atomic_pos'],
                                      'first_error': x['first_error'], 'n_gen_tokens': x['n_gen_tokens']})
                    h = t['heldout_pos'][0] if (t['heldout_pos'] and sp != 'atomic_only') else -9
                    for i, p in enumerate(ppos):
                        g = s + p
                        ki, kl = tki[g], tkl[g]
                        floor = float(kl[-1])                       # bound for anything outside the top 20
                        kp = np.where(ki <= max_tok, tok2prim[np.minimum(ki, max_tok)], -1)
                        tgt = prog[i]
                        prev = prog[i - 1] if i else -1
                        lp_first = float(lp[g])
                        lp_word = float(lp[s:e][w == w[p]].sum())      # every sub-token of this name
                        comp = [c for c in succ.get(prev, []) if c != tgt] if i else []
                        clp, cid, cbound = -np.inf, -1, False
                        for c in comp:
                            m = np.flatnonzero(kp == c)
                            v = float(kl[m[0]]) if len(m) else floor
                            if v > clp:
                                clp, cid, cbound = v, c, not len(m)
                        # best non-target primitive of any kind
                        m = np.flatnonzero((kp >= 0) & (kp != tgt))
                        olp, oid = (float(kl[m[0]]), int(kp[m[0]])) if len(m) else (floor, -1)
                        # stop option at the decision to continue into step i (i >= 1)
                        stop = np.nan
                        if i:
                            if arm == 'P':
                                q = g - 1                              # the '|' position before this name
                                mm = np.flatnonzero(tki[q] == eos)
                                stop = float(tkl[q][mm[0]]) if len(mm) else float(tkl[q][-1])
                            else:
                                mm = np.flatnonzero(ki == ret_tok)
                                stop = float(kl[mm[0]]) if len(mm) else floor
                        rows.append((step, SPLITS.index(sp), k, i, len(prog), tgt, prev, int(i == h + 1 and h >= 0),
                                     int(bool(t['atomic_pos']) and i in t['atomic_pos']), t['phr'][i], lp_first, lp_word,
                                     float(ent[g]), int(kp[0]), clp, cid, int(cbound), olp, oid, stop, floor,
                                     int(x['exact']), int(gen[i] == tgt) if i < len(gen) else 0,
                                     gen[i] if i < len(gen) else -1))
        cols = ['step', 'split', 'k', 'i', 'depth', 'tgt', 'prev', 'junction', 'atomic_here', 'phr', 'lp_first',
                'lp_word', 'entropy', 'top1_prim', 'comp_lp', 'comp_id', 'comp_bound', 'other_lp', 'other_id',
                'stop_lp', 'floor', 'item_exact', 'gen_ok_here', 'gen_here']
        arr = np.array(rows, dtype=np.float64)
        tmp = outp + '.tmp.npz'
        np.savez_compressed(tmp, data=arr.astype(np.float32), cols=np.array(cols))
        os.replace(tmp, outp)
        ip = os.path.join(out_dir, f'items_{arm}_seed{seed}.jsonl')
        with open(ip + '.tmp', 'w', encoding='utf-8') as f:
            for r in items_out:
                f.write(json.dumps(r) + '\n')
        os.replace(ip + '.tmp', ip)
        print(arm, seed, arr.shape, flush=True)


if __name__ == '__main__':
    main()
