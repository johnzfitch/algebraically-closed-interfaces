"""Figures for README.md, drawn only from result files in this repository.

    python analysis/make_figures.py

Writes docs/figures/<name>-light.png and <name>-dark.png. Inputs:
    analysis/results/main_*/per_run.jsonl                    per-run exact match on every split
    analysis/results/decision_20261212/secondary_cuts.json  atomic-only split cut by position
    analysis/results/explore_*/probes_[LP].jsonl             linear probes on final hidden states
    analysis/results/independent_audit_20261212/architecture/seeds.csv
                                                            correct-prefix field losses (Codex audit)
Post hoc and descriptive. The decision-rule numbers come from analysis/analyze_main.py, not from here.
"""
import csv, json, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(ROOT, 'analysis', 'results')
OUT = os.path.join(ROOT, 'docs', 'figures')
MODELS = [('Qwen3.5-2B', 'main_qwen_gc_20261211-031733', 'explore_qwen_20261211', 'qwen', 'Qwen'),
          ('Gemma 4 E2B', 'main_rp_gemma_20261211-181122', 'explore_gemma_20261212', 'gemma', 'Gemma'),
          ('SmolLM3-3B', 'main_rp_smollm3_20261211-181132', 'explore_smollm3_20261212', 'smollm3', 'SmolLM3'),
          ('Scratch 7.5M', 'main_rp_scratch_20261211-181212', 'explore_scratch_20261212', 'scratch', 'Scratch')]
ARMS = ['U', 'L', 'X', 'P']
ARM_NAME = {'U': 'U  uniform (closed)', 'L': 'L  bespoke, local', 'X': 'X  bespoke, crossing', 'P': 'P  pipe'}
# Okabe-Ito, readable in both themes and for colour-blind readers
ARM_COL = {'U': '#0072B2', 'L': '#E69F00', 'X': '#D55E00', 'P': '#009E73'}
THEMES = {'light': dict(fg='#1f2328', mute='#656d76', grid='#d0d7de', bg='#ffffff', band='#eaeef2'),
          'dark': dict(fg='#e6edf3', mute='#8d96a0', grid='#30363d', bg='#0d1117', band='#161b22')}


def per_run(folder):
    rows = [json.loads(l) for l in open(os.path.join(RES, folder, 'per_run.jsonl'), encoding='utf-8') if l.strip()]
    d = defaultdict(dict)
    for r in rows:
        d[r['arm']][r['seed']] = r
    return d


def tci(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def style(t):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': t['fg'],
                         'axes.labelcolor': t['fg'], 'axes.edgecolor': t['grid'], 'xtick.color': t['mute'],
                         'ytick.color': t['mute'], 'axes.facecolor': t['bg'], 'figure.facecolor': t['bg'],
                         'savefig.facecolor': t['bg'], 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': t['grid'], 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'legend.frameon': False, 'axes.titleweight': 'bold', 'axes.titlesize': 11})


def save(fig, name, theme):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f'{name}-{theme}.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)


def gaps(d, arm):
    return {s: 100 * (r['iid.exact'] - r['pair.exact']) for s, r in d[arm].items()}


def fig_gaps(theme, t, data):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=False)
    rng = np.random.default_rng(0)
    for ax, (label, *_), d in zip(axes, MODELS, data):
        for i, a in enumerate(ARMS):
            g = np.array(list(gaps(d, a).values()))
            m, lo, hi = tci(g)
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(g)), g, s=12, color=ARM_COL[a], alpha=0.45, lw=0)
            ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt='o', color=ARM_COL[a], ms=6, capsize=3, lw=1.6)
        ax.axhline(0, color=t['mute'], lw=0.8)
        ax.set_xticks(range(4), ARMS)
        ax.set_title(label + (f'  (n={len(g)})'))
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('IID − held-out-pair exact match (points)')
    fig.suptitle('Generalization gap by interface: seeds (dots), mean and 95% CI', x=0.01, ha='left',
                 color=t['fg'], fontsize=11)
    fig.tight_layout()
    save(fig, 'fig1-gaps', theme)


CONTRASTS = [('Closure', 'X', 'U', 'gap X − gap U  (primary)'), ('Wiring', 'X', 'L', 'gap X − gap L'),
             ('Vocabulary', 'L', 'U', 'gap L − gap U'), ('Brevity', 'P', 'U', 'gap P − gap U')]
MODEL_MARK = ['o', 's', 'D', '^']


def fig_contrasts(theme, t, data):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), sharey=True)
    for ax, (name, a, b, desc) in zip(axes, CONTRASTS):
        for mi, ((label, *_), d) in enumerate(zip(MODELS, data)):
            ga, gb = gaps(d, a), gaps(d, b)
            m, lo, hi = tci([ga[s] - gb[s] for s in sorted(ga)])
            col = t['mute'] if mi == 3 else t['fg']
            y = 3 - mi
            ax.plot([lo, hi], [y, y], color=col, lw=1.8, solid_capstyle='round')
            ax.plot(m, y, MODEL_MARK[mi], color=col, ms=6.5, mfc=t['bg'] if mi == 3 else col)
        ax.axvline(0, color=t['mute'], lw=0.9)
        if name == 'Closure':
            ax.axvspan(-10, 10, color=t['band'], zorder=0)
            ax.axvline(10, color=ARM_COL['X'], lw=1.1, ls='--')
            ax.text(10.6, 3.45, 'support\nbar', color=ARM_COL['X'], fontsize=8, va='top')
            ax.set_xlim(-12, 16)
        ax.set_title(name, loc='left')
        ax.set_xlabel(desc, color=t['mute'], fontsize=9)
        ax.grid(axis='y', visible=False)
        ax.set_ylim(-0.6, 3.6)
    axes[0].set_yticks(range(4), [m[0] for m in MODELS][::-1])
    axes[0].tick_params(axis='y', length=0)
    fig.suptitle('Pre-specified contrasts, points: mean and 95% t-interval over seeds '
                 '(shaded: the null band; scratch hollow, reported separately)',
                 x=0.01, ha='left', color=t['fg'], fontsize=11)
    fig.tight_layout()
    save(fig, 'fig2-contrasts', theme)


def fig_atomic_only(theme, t):
    sc = json.load(open(os.path.join(RES, 'decision_20261212', 'secondary_cuts.json'), encoding='utf-8'))
    seeds = list(csv.DictReader(open(os.path.join(RES, 'independent_audit_20261212', 'architecture', 'seeds.csv'),
                                     encoding='utf-8')))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={'width_ratios': [1.05, 1]})
    w = 0.19
    for mi, (label, _, _, key, _) in enumerate(MODELS):
        mp = sc[key]['splits']['atomic_only, primitive first']['mean_pct']
        for ai, a in enumerate(ARMS):
            ax1.bar(mi + (ai - 1.5) * w, mp[a], w * 0.92, color=ARM_COL[a], label=ARM_NAME[a] if mi == 0 else None)
    ax1.set_xticks(range(4), [m[0] for m in MODELS])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel('exact match (%)')
    ax1.set_title('A. Atomic-only primitive used first', loc='left')
    ax1.legend(loc='lower left', fontsize=8, ncol=2, bbox_to_anchor=(0, -0.42))
    ax1.grid(axis='x', visible=False)
    # B: X-arm loss on the output field, three contexts (Codex audit, correct prefix)
    conds = [('atomic_only_return', 'standalone\nreturn'), ('pair_out', 'familiar predecessor,\nnovel pair'),
             ('atomic_only_out', 'first use as\npredecessor')]
    rng = np.random.default_rng(1)
    for mi, (label, _, _, _, ck) in enumerate(MODELS):
        rows = [r for r in seeds if r['model'] == ck and r['arm'] == 'X']
        for ci, (col, _) in enumerate(conds):
            v = np.array([max(float(r[col]), 1e-7) for r in rows])
            x = ci + (mi - 1.5) * 0.17
            mk = MODEL_MARK[mi]
            ax2.scatter(x + rng.uniform(-0.03, 0.03, len(v)), v, s=10, marker=mk,
                        color=t['mute'] if mi == 3 else ARM_COL['X'], alpha=0.35, lw=0)
            ax2.plot(x, np.exp(np.log(v).mean()), mk, ms=7, color=t['mute'] if mi == 3 else ARM_COL['X'],
                     mfc=t['bg'] if mi == 3 else ARM_COL['X'], label=label if ci == 0 else None)
    ax2.set_yscale('log')
    ax2.set_xticks(range(3), [c[1] for c in conds])
    ax2.set_ylabel('loss on the output field (nats, log)')
    ax2.set_title('B. Arm X, same field, three contexts (correct prefix)', loc='left')
    ax2.text(0.99, 0.02, 'small: one world; large: geometric mean', transform=ax2.transAxes, ha='right',
             va='bottom', color=t['mute'], fontsize=8)
    ax2.legend(fontsize=8, loc='upper left')
    ax2.grid(axis='x', visible=False)
    fig.tight_layout()
    save(fig, 'fig3-atomic-only', theme)


def probe_curve(folder, arm):
    p = os.path.join(RES, folder, f'probes_{arm}.jsonl')
    acc = defaultdict(lambda: [0.0, 0])
    for l in open(p, encoding='utf-8'):
        r = json.loads(l)
        n = r['n_heldout_model_wrong']
        if n and r['A_heldout_when_model_wrong'] == r['A_heldout_when_model_wrong']:
            acc[r['layer']][0] += r['A_heldout_when_model_wrong'] * n
            acc[r['layer']][1] += n
    layers = sorted(acc)
    return np.array(layers), np.array([acc[k][0] / acc[k][1] for k in layers]), acc[layers[0]][1]


def fig_probes(theme, t):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, arm in zip(axes, ['L', 'P']):
        for mi, (label, _, ex, _, _) in enumerate(MODELS):
            L, a, n = probe_curve(ex, arm)
            ax.plot(L / L.max(), a, marker=MODEL_MARK[mi], ms=4, lw=1.5,
                    color=t['mute'] if mi == 3 else ARM_COL[arm], alpha=0.35 + 0.65 * (mi != 3) * (1 - mi * 0.2),
                    mfc=t['bg'] if mi == 3 else None, label=f'{label} ({n} failures)')
        ax.set_title(f'Arm {arm}', loc='left')
        ax.set_xlabel('relative depth (layer / last saved layer)')
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc='upper left')
    axes[0].set_ylabel('probe names the described primitive')
    fig.suptitle('At junctions the model got wrong, the requested primitive is decodable mid-network',
                 x=0.01, ha='left', color=t['fg'], fontsize=11)
    fig.tight_layout()
    save(fig, 'fig4-probes', theme)


def main():
    data = [per_run(m[1]) for m in MODELS]
    for theme, t in THEMES.items():
        style(t)
        fig_gaps(theme, t, data)
        fig_contrasts(theme, t, data)
        fig_atomic_only(theme, t)
        fig_probes(theme, t)
    print('written to', OUT)


if __name__ == '__main__':
    main()
