"""Verify plotted observations as well as the text tables."""
import pytest

pytest.importorskip("matplotlib")
import make_inkling_figures as plot
from estimates import read_json


def test_worlds_and_field_means():
    comp = read_json(plot.COMPARE)["q1_q2"]["all"]
    post = read_json(plot.POSTHOC)
    theme = plot.THEMES["light"]
    ink = [theme["ink"][plot.STYLE_ORDER.index(f)] for f in plot.SELECTED]
    pairs = plot.questions(theme, ink, comp)
    field = plot.pair_and_field(theme, ink, post)
    try:
        for ax, key in zip(pairs.axes, ("name_wrong_gap_pp_PU", "field_gap_XL"), strict=True):
            series = [line for line in ax.lines if line.get_marker() in ("P", "o")]
            assert len(series) == 2
            for line, group in zip(series, ("inkling", "open_mean")):
                assert list(line.get_xdata()) == comp[group][key]["per_seed"]
                assert list(line.get_ydata()) == list(range(8))
        ax = field.axes[1]
        assert ax.get_yscale() == "log"
        means = [line.get_ydata()[0] for line in ax.lines if line.get_marker() in plot.SHAPES]
        for m, value in zip(plot.MODELS, means, strict=True):
            assert value == pytest.approx(post["B"]["per_model"][m]["q2"]["mean"])
    finally:
        plot.plt.close(pairs)
        plot.plt.close(field)


def test_depth_curves_compare_like_lengths():
    comp = read_json(plot.COMPARE)
    curves = plot.depth_curves(comp)
    assert len(curves) == 32
    for split, values in [("depth", [701, 728, 453, 781]), ("depth_pair", [646, 520, 305, 637])]:
        assert [curves[split, a, "Inkling"][-1] * 8 for a in "ULXP"] == values
    comp["q3_depth"]["Inkling"]["P"][0]["8"]["exact"] -= 1
    with pytest.raises(ValueError, match="Depth counts disagree"):
        plot.depth_curves(comp)
