"""Compare the numbers a reader sees to the underlying release tables."""
import json
from pathlib import Path
import re

import pytest

from batch_a import FAMILIES, RESULTS, per_run, select
from verify import CONTRASTS, flip_p, interval

ROOT = Path(__file__).resolve().parents[1]


def table(name, header):
    lines = (ROOT / name).read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.split("|")[1:-1]])
    return rows


def numbers(text):
    return [float(v) for v in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)", text.replace("−", "-"))]


def test_printed_estimates_from_integer_counts():
    summaries = table("README.md", "| Family | Closure in points")
    full = table("RESULTS.md", "| Contrast | Family")
    assert len(summaries) == 4 and len(full) == 16
    for i, (family, summary) in enumerate(select().items()):
        rows = per_run(family, summary)
        gaps = {k: round(300 * r["iid.exact"]) - round(300 * r["pair.exact"]) for k, r in rows.items()}
        for j, (label, (a, b)) in enumerate(CONTRASTS.items()):
            values = [gaps[a, s] - gaps[b, s] for s in range(family.worlds)]
            estimate = interval([v / 3 for v in values])
            p = flip_p(values)
            signs = [sum(v > 0 for v in values), sum(v < 0 for v in values), values.count(0)]
            row = full[4 * j + i]
            assert label in full[4 * j][0].lower()
            assert row[1] == family.label
            assert numbers(row[2]) == pytest.approx(estimate, abs=.00050001)
            assert float(row[3]) == pytest.approx(p, abs=.00005001)
            assert numbers(row[4]) == signs
            if label == "closure":
                assert summaries[i][0].startswith(family.label)
                assert summaries[i][1:3] == row[2:4]


def test_prediction_scorecard_reads_only_the_prespecified_cells():
    scorecard = table("README.md", "| Prediction | Gemma")
    assert len(scorecard) == 10
    for column, family in enumerate(FAMILIES[1:], 1):
        predictions = json.loads((RESULTS / family.explore / "predictions.json").read_bytes())["predictions"]
        scored = {1, 3, 5, 7, 8} if family.label == "Scratch" else set(range(1, 10))
        for i in range(1, 10):
            assert scorecard[i - 1][0].startswith(f"P{i} ")
            passed = predictions[f"P{i}"]["agrees"]
            expected = ("Met" if passed else "Miss") if i in scored else "—"
            assert scorecard[i - 1][column] == expected
        hits = sum(predictions[f"P{i}"]["agrees"] for i in scored)
        assert numbers(scorecard[-1][column]) == [hits, len(scored)]
