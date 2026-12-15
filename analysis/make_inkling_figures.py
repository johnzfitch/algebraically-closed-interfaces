"""Build the Inkling figures (both themes) from published result files only. No training archive required.

    python analysis/make_inkling_figures.py --out <new directory>

Reads analysis/results/inkling_posthoc_20261215c/posthoc.json (exploratory checks written after the Inkling
results were read) and analysis/results/inkling_main_20261215/inkling_compare.json (frozen comparison script).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_figures import MARKERS, THEMES, WIDTH, save, style
from verify import interval

HERE = Path(__file__).resolve().parent
POSTHOC = HERE / "results/inkling_posthoc_20261215c/posthoc.json"
COMPARE = HERE / "results/inkling_main_20261215/inkling_compare.json"
ARMS = "ULXP"
MODELS = ["Inkling", "Qwen", "Gemma", "SmolLM3"]
# Inkling takes a fifth colour; the open families keep their Batch A colours.
INKLING = {"light": "#7a3f9e", "dark": "#cba1ff"}
SHAPES = ["P", *MARKERS[:3]]


def colours(theme, t):
    return [INKLING[theme], *t["ink"][:3]]


def contrasts(t, ink, post):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=.14, h_pad=.12, wspace=.05, hspace=.09)
    for ax, (key, name, a, b) in zip(axes.flat, [("closure", "Closure", "X", "U"), ("wiring", "Wiring", "X", "L"),
                                                 ("vocabulary", "Vocabulary", "L", "U"),
                                                 ("brevity", "Brevity", "P", "U")]):
        ax.set_title(f"{name}    {a} − {b}", loc="left")
        ax.set_ylim(-.53, 3.53)
        ax.set_yticks(range(4), MODELS[::-1])
        ax.set_xlim(-32, 32)
        ax.set_xticks([-30, -15, 0, 15, 30])
        ax.grid(axis="x")
        ax.axvline(0, color=t["dim"], lw=1)
        for i, m in enumerate(MODELS):
            est, lo, hi = interval(post["A"]["contrast"][m][key]["per_seed"])
            y = 3 - i
            ax.plot([lo, hi], [y, y], color=ink[i], lw=3.2 if i == 0 else 2.4, solid_capstyle="round")
            ax.plot(est, y, marker=SHAPES[i], ms=9 if i == 0 else 8, color=ink[i], mew=1.6)
            ax.text(1.03, y, f"{est:+.1f}".replace("-", "−"), color=ink[i], fontweight="bold",
                    transform=ax.get_yaxis_transform(), va="center", ha="left")
        ax.axhspan(2.5, 3.5, color=t["band"], zorder=0)
    fig.supxlabel("Difference in generalization gaps (percentage points)", fontsize=11)
    return fig


def dots(ax, t, colour, shape, x, values, width, log=False):
    dx = np.linspace(-width, width * .4, len(values))
    ax.scatter(x + dx, values, s=20, alpha=.68, color=colour, linewidths=0, clip_on=False, zorder=3)
    centre = x + width * .91
    if log:
        m = float(np.exp(np.mean(np.log(values))))
        ax.plot(centre, m, marker=shape, ms=8, mec=t["bg"], mew=1.1, mfc=colour, ls="none", zorder=5)
        return
    m, lo, hi = interval(values)
    ax.errorbar(centre, m, yerr=[[m - lo], [hi - m]], ecolor=colour, lw=2, capsize=3, capthick=1.7, zorder=4)
    ax.plot(centre, m, marker=shape, ms=8, mec=t["bg"], mew=1.1, mfc=colour, ls="none", zorder=5)


def pair_and_field(t, ink, post):
    fig, (acc, fld) = plt.subplots(2, 1, figsize=(WIDTH, 6.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=.16, h_pad=.13, hspace=.13)
    acc.set_title("A    Exact match on held-out pairs, by arm", loc="left")
    acc.set_ylabel("Exact match (%)")
    acc.set_ylim(44, 103)
    acc.set_yticks([50, 60, 70, 80, 90, 100])
    acc.set_xlim(-.55, 15.55)
    acc.set_xticks(range(16), list(ARMS) * 4)
    acc.grid(axis="y")
    for i, m in enumerate(MODELS):
        for j, arm in enumerate(ARMS):
            dots(acc, t, ink[i], SHAPES[i], 4 * i + j, post["A"]["pair_acc"][m][arm]["per_seed"], .32)
        acc.text(4 * i + 1.5, 46, m, color=ink[i], ha="center", weight="bold")
        if i:
            acc.axvline(4 * i - .5, color=t["grid"], lw=1)
    acc.axvspan(-.55, 3.5, color=t["band"], zorder=0)

    fld.set_title("B    Extra field loss when an operation first feeds the next one, X minus L", loc="left")
    fld.set_ylabel("Nats, log scale")
    fld.set_yscale("log")
    fld.set_ylim(5e-4, 20)
    fld.set_yticks([1e-3, 1e-2, 1e-1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    fld.set_xlim(-.6, 3.6)
    fld.set_xticks(range(4), MODELS)
    for lab, c in zip(fld.get_xticklabels(), ink):
        lab.set_color(c)
        lab.set_fontweight("bold")
    fld.grid(axis="y")
    fld.axvspan(-.6, .5, color=t["band"], zorder=0)
    for i, m in enumerate(MODELS):
        values = post["B"]["per_model"][m]["q2"]["per_seed"]
        if min(values) <= 0:
            raise ValueError(f"{m}: a non-positive world value cannot go on the log axis")
        dots(fld, t, ink[i], SHAPES[i], i, values, .28, log=True)
    return fig


def depth(t, ink, comp):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 3.9), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=.09, h_pad=.1)
    depths = ["4", "5", "6", "7", "8"]
    for ax, arm in zip(axes, ARMS):
        ax.set_title(arm, loc="left")
        ax.set_xticks(range(4, 9))
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y")
        for i, m in enumerate(MODELS):
            seeds = comp["q3_depth"][m][arm]
            y = [100 * np.mean([s[d].get("exact", 0) / s[d]["n"] for s in seeds]) for d in depths]
            ax.plot(range(4, 9), y, color=ink[i], lw=2.6 if i == 0 else 1.8, marker=SHAPES[i], ms=6.5,
                    mew=1.5, zorder=4 if i == 0 else 3)
    axes[0].set_ylabel("Exact match (%)")
    handles = [plt.Line2D([], [], color=c, marker=s, lw=2, label=m) for m, c, s in zip(MODELS, ink, SHAPES)]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Operations in the program (training used one to three)", fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    post = json.loads(POSTHOC.read_text(encoding="utf8"))
    comp = json.loads(COMPARE.read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=False)
    for theme, t in THEMES.items():
        ink = colours(theme, t)
        with plt.rc_context(style(t)):
            save(contrasts(t, ink, post), args.out / f"fig5-inkling-contrasts-{theme}.png")
            save(pair_and_field(t, ink, post), args.out / f"fig6-inkling-pair-field-{theme}.png")
            save(depth(t, ink, comp), args.out / f"fig7-inkling-depth-{theme}.png")
    print("Figures written to", args.out)


if __name__ == "__main__":
    main()
