"""Build the Inkling figures (both themes) from published result files only. No training archive required.

    python analysis/make_inkling_figures.py --out <new directory>

Reads analysis/results/inkling_posthoc_20261215c/posthoc.json (exploratory checks written after the Inkling
results were read), analysis/results/inkling_main_20261215/inkling_compare.json (frozen comparison), and
the four pretrained per-run tables (additional Depth + Pair comparison).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from batch_a import FAMILIES, INKLING, RESULTS, per_run
from estimates import ARMS, count, interval
from make_figures import MARKERS, STYLE_ORDER, THEMES, WIDTH, save, style

HERE = Path(__file__).resolve().parent
POSTHOC = HERE / "results/inkling_posthoc_20261215c/posthoc.json"
COMPARE = HERE / "results/inkling_main_20261215/inkling_compare.json"
SELECTED = (INKLING, *FAMILIES[:3])
MODELS = [f.label for f in SELECTED]
SHAPES = [MARKERS[STYLE_ORDER.index(f)] for f in SELECTED]


def questions(t, ink, comparison):
    """Show the paired observations behind the two directional predictions."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.25), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=.15, h_pad=.10, wspace=.08)
    for ax, (key, title, label) in zip(axes, [
        ("name_wrong_gap_pp_PU", "Q1    Next-name penalty", "P − U (percentage points)"),
        ("field_gap_XL", "Q2    Field in a new role", "Adjusted X − L (nats, log scale)"),
    ]):
        ax.set_title(title, loc="left")
        ax.set_xlabel(label, labelpad=9)
        ax.set_ylim(7.55, -.55)
        ax.set_yticks(range(8))
        ax.grid(axis="x")
        x = comparison["inkling"][key]["per_seed"]
        ref = comparison["open_mean"][key]["per_seed"]
        if key == "name_wrong_gap_pp_PU":
            ax.set_xlim(-21, 35)
            ax.set_xticks(range(-20, 31, 10))
            ax.axvline(0, color=t["dim"], lw=1)
        else:
            if min(*x, *ref) <= 0:
                raise ValueError("Non-positive field cost")
            ax.set_xscale("log")
            ax.set_xlim(.0007, 4.5)
            ax.set_xticks([.001, .01, .1, 1, 3], ["0.001", "0.01", "0.1", "1", "3"])
            ax.minorticks_off()
        ax.hlines(range(8), x, ref, color=t["dim"], lw=1.5)
        ax.plot(x, range(8), ls="none", marker=SHAPES[0], ms=10, color=ink[0], label="Inkling")
        ax.plot(ref, range(8), ls="none", marker="o", ms=7, mew=1.7, mfc=t["bg"], mec=t["dim"],
                label="Mean of Qwen, Gemma and SmolLM3")
    axes[0].set_ylabel("World")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    return fig


def dots(ax, t, colour, shape, x, values, width):
    dx = np.linspace(-width, width * .4, len(values))
    ax.scatter(x + dx, values, s=20, alpha=.68, color=colour, linewidths=0, clip_on=False, zorder=3)
    centre = x + width * .91
    m, lo, hi = interval(values)
    if ax.get_yscale() == "log" and min(lo, *values) <= 0:
        raise ValueError("Non-positive point or interval on a log axis")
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

    fld.set_title("B    Extra field loss on first use as a predecessor, X minus L", loc="left")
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
        dots(fld, t, ink[i], SHAPES[i], i, values, .28)
    return fig


def depth_curves(comp):
    """There are 100 prompts per world, length and split. Counts already give percentages."""
    curves = {}
    for family in SELECTED:
        m = family.label
        grid = per_run(family, RESULTS / family.main / "summary.json")
        for arm in ARMS:
            for split in ("depth", "depth_pair"):
                curve = []
                for d in range(4, 9):
                    values = [count(grid[arm, s][f"{split}.d{d}"], 100) for s in range(8)]
                    if split == "depth":
                        table = comp["q3_depth"][m][arm]
                        if values != [r[str(d)]["exact"] for r in table]:
                            raise ValueError(f"Depth counts disagree for {m} {arm} {d}")
                    curve.append(sum(values) / 8)
                curves[split, arm, m] = curve
    return curves


def depth(t, ink, curves):
    fig = plt.figure(figsize=(WIDTH, 7.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=.12, h_pad=.08, hspace=.08)
    rows = [("depth", "A    Depth   ·   All adjacent pairs seen in training"),
            ("depth_pair", "B    Depth + Pair   ·   One adjacent pair held out")]
    for panel, (split, title) in zip(fig.subfigures(2, 1), rows):
        panel.suptitle(title, fontsize=13, fontweight="bold", ha="left", x=.02)
        axes = panel.subplots(1, 4, sharey=True)
        for ax, arm, label in zip(axes, ARMS, ("Shared", "Local", "Cross-step", "Pipe")):
            ax.set_title(f"{arm}   {label}", fontsize=11, color=t["dim"], loc="left")
            ax.set_xticks(range(4, 9))
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y")
            for i, m in enumerate(MODELS):
                ax.plot(range(4, 9), curves[split, arm, m], color=ink[i], lw=2.6 if i == 0 else 1.8,
                        marker=SHAPES[i], ms=6.5, mew=1.5, zorder=4 if i == 0 else 3)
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
    curves = depth_curves(comp)
    args.out.mkdir(parents=True, exist_ok=False)
    for theme, t in THEMES.items():
        ink = [t["ink"][STYLE_ORDER.index(f)] for f in SELECTED]
        with plt.rc_context(style(t)):
            save(questions(t, ink, comp["q1_q2"]["all"]), args.out / f"fig5-inkling-contrasts-{theme}.png")
            save(pair_and_field(t, ink, post), args.out / f"fig6-inkling-pair-field-{theme}.png")
            save(depth(t, ink, curves), args.out / f"fig7-inkling-depth-{theme}.png")
    print("Figures written to", args.out)


if __name__ == "__main__":
    main()
