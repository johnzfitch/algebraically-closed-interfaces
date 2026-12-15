"""Draw the primary plots for all families and the two Batch A follow-ups.

Use a fresh --out directory. A replacement --summary replays the four
historical Batch A families and requires --primary-only.
"""
import argparse
from collections import defaultdict
import csv
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from batch_a import FAMILIES, HERE, INKLING, RESULTS, per_run, select
from estimates import ARMS, count, interval

# This width is exactly representable and gives 1,845 pixels at 180 dpi.
WIDTH = 10.25
LABELS = [f.label for f in FAMILIES]
STYLE_ORDER = FAMILIES + (INKLING,)
MARKERS = ["o", "s", "D", "^", "P"]
THEMES = {
    "light": dict(bg="#ffffff", fg="#1d2735", dim="#475769", grid="#d8e0e8",
                  band="#e6eef9", bar="#ae4332", ink=["#135ca1", "#b34e0c", "#00755e", "#58657a", "#7a3f9e"]),
    "dark": dict(bg="#0d1117", fg="#f1f5fc", dim="#b2bfcd", grid="#313c4a",
                 band="#182b41", bar="#ff9d83", ink=["#74bfff", "#ffa765", "#54dabb", "#c1c7d6", "#cba1ff"]),
}


def style(t):
    return {
        "font.family": "DejaVu Sans", "font.size": 11, "text.color": t["fg"],
        "axes.labelcolor": t["dim"], "axes.facecolor": t["bg"], "axes.axisbelow": True,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlepad": 10,
        "figure.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "xtick.color": t["dim"], "ytick.color": t["dim"],
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "grid.color": t["grid"], "grid.linewidth": .8,
        **{f"axes.spines.{side}": False for side in ("top", "bottom", "right", "left")},
    }


def save(fig, path):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as f:
        f.write(buf.getvalue())
    os.replace(temp, path)


def paired_gaps(paths):
    result = {}
    for family, path in paths.items():
        grid = per_run(family, path)
        by_arm = {}
        for arm in ARMS:
            scores = [grid[arm, seed] for seed in range(family.worlds)]
            by_arm[arm] = [(count(r["iid.exact"], 300) - count(r["pair.exact"], 300)) / 3
                           for r in scores]
        result[family] = by_arm
    return result


def contrasts(t, gaps):
    n = len(gaps)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.8 + .85 * (n - 4)), layout="constrained")
    fig.get_layout_engine().set(w_pad=.14, h_pad=.12, wspace=.05, hspace=.09)
    for ax, (name, a, b) in zip(axes.flat, [("Closure", "X", "U"), ("Wiring", "X", "L"),
                                           ("Vocabulary", "L", "U"), ("Brevity", "P", "U")]):
        primary = name == "Closure"
        ax.set_title(f"{name}    {a} − {b}", loc="left")
        ax.set_ylim(-.53, n - .47)
        ax.set_yticks(range(n), [f.label for f in reversed(gaps)])
        estimates = [interval([x - y for x, y in zip(group[a], group[b], strict=True)])
                     for group in gaps.values()]
        base = 13 if primary and INKLING not in gaps else 32
        bound = max(base, max(abs(v) for row in estimates for v in row) * 1.04)
        ax.set_xlim(-bound, bound)
        if bound == base:
            ax.set_xticks(range(-10, 11, 5) if base == 13 else range(-30, 31, 10))
        ax.grid(axis="x")
        if primary:
            ax.axvspan(-10, 10, color=t["band"], zorder=0)
            ax.axvline(10, color=t["bar"], lw=1.6, ls=(0, (4, 3)))
        ax.axvline(0, color=t["dim"], lw=1)
        for y, (family, (m, lo, hi)) in enumerate(zip(reversed(gaps), reversed(estimates), strict=True)):
            i = STYLE_ORDER.index(family)
            color = t["ink"][i]
            ax.plot([lo, hi], [y, y], color=color, lw=2.4, solid_capstyle="round")
            ax.plot(m, y, marker=MARKERS[i], ms=8, color=color,
                    mfc=t["bg"] if family.label == "Scratch" else color, mew=1.6)
            ax.text(1.03, y, f"{m:+.3f}".replace("-", "−"), color=color, fontweight="bold",
                    transform=ax.get_yaxis_transform(), va="center", ha="left")
    fig.supxlabel("Difference in generalization gaps (percentage points)", fontsize=11)
    return fig


def worlds(ax, t, i, x, values, width, bars=False):
    """Spread small dots deterministically. Offset the world mean so it stays visible."""
    color = t["ink"][i]
    dx = np.linspace(-width, width * .4, len(values))
    rng = np.random.default_rng(i)
    ax.scatter(x + rng.permutation(dx), values, s=20, alpha=.68, color=color,
               linewidths=0, clip_on=False, zorder=3)
    m = mean(values)
    center = x + width * .91
    if bars:
        _, lo, hi = interval(values)
        ax.errorbar(center, m, yerr=[[m - lo], [hi - m]], ecolor=color,
                    lw=2, capsize=3, capthick=1.7, zorder=4)
    ax.plot(center, m, marker=MARKERS[i], ms=8, mec=t["bg"], mew=1.1,
            mfc=color, ls="none", zorder=5)


def by_world(t, gaps):
    fig, axes = plt.subplots(1, len(gaps), figsize=(WIDTH, 3.65), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=.09, h_pad=.1)
    extent = [v for group in gaps.values() for values in group.values() for v in (*values, *interval(values))]
    limits = min(-6, min(extent) - 2), max(54, max(extent) + 2)
    for ax, (family, group) in zip(axes, gaps.items(), strict=True):
        i = STYLE_ORDER.index(family)
        ax.set_title(f"{family.label}  ({len(group['X'])})", color=t["ink"][i])
        ax.set_xticks(range(4), ARMS)
        ax.set_xlim(-.5, 3.5)
        ax.set_ylim(*limits)
        if limits == (-6, 54):
            ax.set_yticks(range(0, 51, 10))
        ax.grid(axis="y")
        ax.axhline(0, color=t["dim"], lw=1)
        for j, arm in enumerate(ARMS):
            worlds(ax, t, i, j, group[arm], .31, bars=True)
    axes[0].set_ylabel("IID − Pair (points)")
    return fig


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def atomic(t):
    first = table(HERE / "review/first_by_world.csv")
    seeds = table(RESULTS / "independent_audit_20261212/architecture/seeds.csv")
    fig, (acc, loss) = plt.subplots(2, 1, figsize=(WIDTH, 6.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=.16, h_pad=.13, hspace=.13)
    acc.set_title("A    Programs starting with an atomic-only operation", loc="left")
    acc.set_ylabel("Exact match (%)")
    acc.set_yticks(range(0, 101, 25))
    acc.set_ylim(0, 108)
    acc.set_xlim(-.55, 15.55)
    acc.set_xticks(range(16), list(ARMS) * 4)
    acc.grid(axis="y")
    for i, family in enumerate(FAMILIES):
        for j, arm in enumerate(ARMS):
            values = [100 * int(r["exact"]) / int(r["n"]) for r in first
                      if r["model"] == family.label and r["arm"] == arm]
            worlds(acc, t, i, 4 * i + j, values, .32)
        acc.text(4 * i + 1.5, 4, family.label, color=t["ink"][i], ha="center", weight="bold")
        if i:
            acc.axvline(4 * i - .5, color=t["grid"], lw=1)

    loss.set_title("B    Predicting the output field in X with a correct prefix", loc="left")
    loss.set_ylabel("Loss (nats, log scale)")
    loss.set_yscale("log")
    loss.set_yticks([1e-6, 1e-4, 1e-2, 1])
    loss.set_ylim(2e-7, 23)
    loss.set_xlim(-.55, 11.55)
    loss.set_xticks(range(12), LABELS * 3, fontsize=9)
    loss.grid(axis="y")
    loss.axvspan(7.5, 11.55, color=t["band"], zorder=0)
    loss.axvline(3.5, color=t["grid"], lw=1)
    contexts = [("atomic_only_return", "Alone"), ("atomic_only_out", "First use in a chain"),
                ("pair_out", "Pair reference")]
    for j, (field, label) in enumerate(contexts):
        loss.text(4 * j + 1.5, -.21, label, ha="center", va="top", weight="bold",
                  transform=loss.get_xaxis_transform())
        for i, family in enumerate(FAMILIES):
            values = [float(r[field]) for r in seeds if r["model"] == family.label and r["arm"] == "X"]
            worlds(loss, t, i, 4 * j + i, values, .3)
    return fig


def curve(family, arm):
    totals = defaultdict(lambda: [0, 0])
    for line in (RESULTS / family.explore / f"probes_{arm}.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        n = row["n_heldout_model_wrong"]
        if n:
            item = totals[row["layer"]]
            item[0] += count(row["A_heldout_when_model_wrong"], n)
            item[1] += n
    layers = sorted(totals)
    sizes = {n for _, n in totals.values()}
    if len(sizes) != 1:
        raise ValueError(f"Inconsistent layer denominators in {family.label} {arm}")
    n = sizes.pop()
    return layers, [100 * totals[layer][0] / n for layer in layers], n


def probes(t):
    fig, axes = plt.subplots(4, 3, figsize=(WIDTH, 6.95), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=.12, h_pad=.08, wspace=.03, hspace=.035)
    for j, title in enumerate(["L   Local", "X   Crossing", "P   Pipe"]):
        axes[0, j].set_title(title, loc="left")
    for i, family in enumerate(FAMILIES):
        color = t["ink"][i]
        axes[i, 0].set_ylabel(family.label, rotation=0, ha="right", va="center",
                             labelpad=9, color=color, weight="bold")
        for j, arm in enumerate("LXP"):
            ax = axes[i, j]
            layers, rates, n = curve(family, arm)
            relative = np.array(layers) / layers[-1]
            ax.set_xlim(0, 1.035)
            ax.set_ylim(-5, 107)
            ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
            ax.set_yticks([0, 60, 100])
            ax.axhline(0, color=t["grid"], lw=.9)
            ax.axhline(60, color=t["dim"], lw=.9, ls=(0, (3, 3)))
            ax.plot(relative, rates, color=color, lw=1.9, marker=MARKERS[i], ms=3,
                    ls=["-", (0, (4, 1)), (0, (5, 1, 1, 1)), (0, (2, 1))][i])
            if n >= 50 and family.label != "Scratch":
                k = layers.index(round(.75 * layers[-1]))
                ax.plot(relative[k], rates[k], "o", ms=9, mfc=t["bg"], mec=color, mew=2.4)
            ax.text(.01, .98, f"n = {n}", transform=ax.transAxes, va="top", color=t["dim"], fontsize=10)
    fig.suptitle("Probe accuracy on names the model missed (%)", fontsize=13, weight="bold")
    fig.supxlabel("Layer index / final layer index", fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--summary", action="append", default=[], type=Path)
    args = parser.parse_args()
    if args.summary and not args.primary_only:
        parser.error("Replacement summaries require --primary-only")
    paths = select(args.summary)
    if not args.summary:
        # Show the four pretrained families together, followed by the control.
        control = FAMILIES[-1]
        paths[INKLING] = RESULTS / INKLING.main / "summary.json"
        paths[control] = paths.pop(control)
    gaps = paired_gaps(paths)
    args.out.mkdir(parents=True, exist_ok=False)
    for theme, t in THEMES.items():
        with plt.rc_context(style(t)):
            save(contrasts(t, gaps), args.out / f"fig1-contrasts-{theme}.png")
            save(by_world(t, gaps), args.out / f"fig2-gaps-{theme}.png")
            if not args.primary_only:
                save(atomic(t), args.out / f"fig3-atomic-only-{theme}.png")
                save(probes(t), args.out / f"fig4-probes-{theme}.png")
    print("Figures written to", args.out)


if __name__ == "__main__":
    main()
