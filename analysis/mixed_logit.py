"""Mixed logistic model with an arm x split term and average marginal effects (PLAN.md, "Inference at the seed
level"), for ONE model's main runs. Read-only on runs/.

    python analysis/mixed_logit.py configs/jobs/<list>.json <out.json>

SPECIFIED AFTER UNBLINDING (2026-12-12), AND NOT USABLE: BOTH FITS ARE DEGENERATE ON THIS DATA. NO NUMBER FROM
THIS SCRIPT IS REPORTED AS A RESULT. PLAN names the model but not its terms; the terms below were chosen after
the Qwen, Gemma, SmolLM3 and scratch main scores had been read. Tried on Qwen only:
  1. posterior mode with a Laplace covariance (fit_map): the joint mode of 2,616 chain effects and their sd runs
     to sd = 0 (gradient norm 6e9, cell logits of 23, P Pair fitted at 39% against 93.9% observed);
     analysis/results/mixed_logit_20261212/qwen_fit_map_degenerate.json.
  2. mean-field variational Bayes (fit_vb, the code below): overflow, cell logits of -52 to +102, random-effect
     sd 119, population-averaged cells 40 to 77% against 82 to 100% observed; qwen_fit_vb_degenerate.json.
Cause: several cells are at or within a few items of 100% (Qwen U and P IID are 2400 of 2400), so the cell
logits are not identified and trade off against the random-effect sd. The script is kept as the record of what
was tried. The question PLAN wanted from it (does a contrast keep its direction on the log-odds scale?) is
answered by analysis/logit_check.py instead.

  rows      one per (seed, arm, split in {iid, pair}, item); outcome = exact program match at the final eval
  fixed     the 8 arm x split cell logits (no intercept; this is the full arm x split model)
  random    intercept for the run-by-split cell (seed, arm, split): how much one run's IID or Pair logit moves
            intercept for the latent chain (seed, program), shared by the four arms and the phrasings
  fit       statsmodels BinomialBayesMixedGLM, mean-field variational Bayes (fit_vb),
            normal prior sd 5 on the cell logits, sd 1 on the log sd of each variance component
  reported  (a) logit scale: interaction (pair - iid in arm A) - (pair - iid in arm B), sign flipped so that a
                positive number means a larger gap in A, as in the probability-scale contrasts;
            (b) average marginal effects: each cell's probability averaged over both random effects
                (population-averaged, 41-point Gauss-Hermite), gap = P(iid) - P(pair), contrasts of gaps;
                intervals from 4000 draws of (cell logits, log sds) from the variational normal.
Statsmodels lives in scratch/analysis_env/site (pip --target, --no-deps), not in .venv, so .venv keeps the
package set every run was made with.
"""
import json
import os
import sys

import numpy as np
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
sys.path.insert(0, os.path.join(HERE, '..', 'scratch', 'analysis_env', 'site'))
from jobs_common import ROOT, finished_attempt, run_dir  # noqa: E402
import statsmodels  # noqa: E402
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM  # noqa: E402

ARMS = ['U', 'L', 'X', 'P']
SPL = ['iid', 'pair']
CON = {'closure (gap X - gap U)': ('X', 'U'), 'wiring (gap X - gap L)': ('X', 'L'),
       'vocabulary (gap L - gap U)': ('L', 'U'), 'brevity (gap P - gap U)': ('P', 'U')}


def main():
    jobs = json.load(open(sys.argv[1], encoding='utf-8'))
    out = sys.argv[2]
    cov = jobs[0]['args']['coverage']
    y, cell, rs, ch = [], [], [], []
    rs_ix, ch_ix = {}, {}
    for j in jobs:
        a = j['args']
        att = finished_attempt(run_dir(j))
        step = json.load(open(os.path.join(att, 'config.json'), encoding='utf-8'))['stop_at']
        sd = os.path.join(ROOT, 'data', 'exp1', f'seed{a["seed"]}', cov)
        for sp in SPL:
            T = [json.loads(l) for l in open(os.path.join(sd, f'test_{sp}.jsonl'), encoding='utf-8')]
            E = [json.loads(l) for l in open(os.path.join(att, 'eval', f'step_{step:06d}', f'{sp}.jsonl'), encoding='utf-8')]
            for t, x in zip(T, E):
                assert t['id'] == x['id']
                y.append(int(x['exact']))
                cell.append(ARMS.index(a['arm']) * 2 + SPL.index(sp))
                rs.append(rs_ix.setdefault((a['seed'], a['arm'], sp), len(rs_ix)))
                ch.append(ch_ix.setdefault((a['seed'], tuple(t['prog'])), len(ch_ix)))
    y, cell, rs, ch = map(np.array, (y, cell, rs, ch))
    n = len(y)
    X = np.zeros((n, 8))
    X[np.arange(n), cell] = 1
    Z = sparse.hstack([sparse.csr_matrix((np.ones(n), (np.arange(n), rs)), shape=(n, len(rs_ix))),
                       sparse.csr_matrix((np.ones(n), (np.arange(n), ch)), shape=(n, len(ch_ix)))]).tocsr()
    ident = np.r_[np.zeros(len(rs_ix), int), np.ones(len(ch_ix), int)]
    names = [f'{a}.{s}' for a in ARMS for s in SPL]
    m = BinomialBayesMixedGLM(y, X, Z, ident, vcp_p=1, fe_p=5, fep_names=names, vcp_names=['run_x_split', 'chain'])
    r = m.fit_vb(fit_method='L-BFGS-B', minim_opts={'maxiter': 20000, 'maxfun': 200000}, rng=20261212)
    k = 8 + 2
    mean = np.r_[r.fe_mean, r.vcp_mean]
    C = np.diag(np.r_[r.fe_sd, r.vcp_sd] ** 2)          # mean-field: independent normals
    opt = r.optim_retvals
    res = {'jobs': sys.argv[1], 'model': jobs[0]['args']['model'], 'n_rows': int(n), 'n_run_split': len(rs_ix),
           'n_chain': len(ch_ix), 'statsmodels': statsmodels.__version__,
           'converged': bool(opt.success), 'optimizer_message': str(opt.message), 'n_iter': int(opt.nit),
           'grad_norm': float(np.sqrt(np.sum(opt.jac ** 2))),
           'cell_logit': {nm: [float(mean[i]), float(np.sqrt(C[i, i]))] for i, nm in enumerate(names)},
           'observed_cell_pct': {nm: float(100 * y[cell == i].mean()) for i, nm in enumerate(names)},
           'sd_run_x_split': float(np.exp(mean[8])), 'sd_chain': float(np.exp(mean[9])),
           'log_sd_se': [float(np.sqrt(C[8, 8])), float(np.sqrt(C[9, 9]))]}

    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(41)
    gh_w = gh_w / gh_w.sum()

    def cellp(beta, lsd):                       # beta (..., 8), lsd (..., 2) -> population-averaged probabilities
        s = np.sqrt(np.exp(2 * lsd[..., 0]) + np.exp(2 * lsd[..., 1]))
        eta = beta[..., None] + s[..., None, None] * gh_x
        return (gh_w / (1 + np.exp(-eta))).sum(-1)

    def gaps(p):                                # (..., 8) -> dict arm -> gap in points
        return {a: 100 * (p[..., 2 * i] - p[..., 2 * i + 1]) for i, a in enumerate(ARMS)}
    rng = np.random.default_rng(20261212)
    w, V = np.linalg.eigh(C)
    draws = mean + (rng.standard_normal((4000, k)) * np.sqrt(np.clip(w, 0, None))) @ V.T
    p0, pd_ = cellp(mean[:8], mean[8:]), cellp(draws[:, :8], draws[:, 8:])
    g0, gd = gaps(p0), gaps(pd_)
    res['population_averaged_cell_pct'] = {nm: float(100 * p0[i]) for i, nm in enumerate(names)}
    res['ame_gap_pp'] = {a: {'at_mode': float(g0[a]), 'ci95': [float(q) for q in np.percentile(gd[a], [2.5, 97.5])]}
                         for a in ARMS}
    res['ame_contrast_pp'], res['logit_interaction'] = {}, {}
    for nm, (hi, lo) in CON.items():
        d = gd[hi] - gd[lo]
        res['ame_contrast_pp'][nm] = {'at_mode': float(g0[hi] - g0[lo]), 'ci95': [float(q) for q in np.percentile(d, [2.5, 97.5])],
                                      'share_of_draws_above_0': float((d > 0).mean())}
        v = np.zeros(k)
        ih, il = ARMS.index(hi), ARMS.index(lo)
        v[2 * ih], v[2 * ih + 1], v[2 * il], v[2 * il + 1] = 1, -1, -1, 1      # (iid - pair) in hi minus in lo
        est, se = float(v @ mean), float(np.sqrt(v @ C @ v))
        res['logit_interaction'][nm] = {'estimate': est, 'se': se, 'ci95': [est - 1.96 * se, est + 1.96 * se]}
    with open(out + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
