"""Compare the numbers a reader sees to the underlying release tables."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import mean

import pytest

from batch_a import FAMILIES, INKLING, RESULTS, per_run, select
from estimates import ARMS, CONTRASTS, count, flip_p, interval, read_json
from verify_inkling import FROZEN, POST

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "analysis/review/inkling"
PRETRAINED = (*FAMILIES[:3], INKLING)
SEEDS = range(8)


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
    text = re.sub(r"(?<=\d),(?=\d)", "", text.replace("−", "-"))
    return [float(v) for v in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)", text)]


def test_printed_estimates_from_integer_counts():
    summaries = table("README.md", "| Family | Closure in points")
    full = table("RESULTS.md", "| Contrast | Family")
    arm_table = table("RESULTS.md", "| Family | Worlds |")
    paths = {**select(), INKLING: RESULTS / INKLING.main / "summary.json"}
    n = len(paths)
    assert len(summaries) == len(arm_table) == n and len(full) == 4 * n
    for i, family in enumerate((*PRETRAINED, FAMILIES[-1])):
        rows = per_run(family, paths[family])
        gaps = {k: round(300 * r["iid.exact"]) - round(300 * r["pair.exact"]) for k, r in rows.items()}
        assert arm_table[i][:2] == [family.label, str(family.worlds)]
        for a, cell in zip(ARMS, arm_table[i][2:], strict=True):
            assert float(cell) == pytest.approx(mean(gaps[a, s] / 3 for s in range(family.worlds)), abs=.00050001)
        for j, (label, (a, b)) in enumerate(CONTRASTS.items()):
            values = [gaps[a, s] - gaps[b, s] for s in range(family.worlds)]
            estimate = interval([v / 3 for v in values])
            p = flip_p(values)
            signs = [sum(v > 0 for v in values), sum(v < 0 for v in values), values.count(0)]
            row = full[n * j + i]
            assert label in full[n * j][0].lower()
            assert row[1] == family.label
            assert numbers(row[2]) == pytest.approx(estimate, abs=.00050001)
            assert float(row[3]) == pytest.approx(p, abs=.00005001)
            assert numbers(row[4]) == signs
            if label == "closure":
                assert summaries[i][0].startswith(family.label)
                assert summaries[i][1:3] == row[2:4]
                x, u = (sum(300 - count(rows[arm, s]["pair.exact"], 300) for s in range(family.worlds))
                        for arm in "XU")
                assert numbers(summaries[i][3]) == pytest.approx([x, u, 100 * (u / x - 1)], abs=.050001)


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


def cases(filename):
    path = CASES / filename
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def check_interval(cell, x, digits):
    assert numbers(cell) == pytest.approx(interval(x), abs=.500001 * 10**-digits)


def check_test(row, integers):
    assert float(row[-2]) == pytest.approx(flip_p(integers), abs=.00005001)
    assert numbers(row[-1]) == [sum(v > 0 for v in integers), sum(v < 0 for v in integers), integers.count(0)]


def test_inkling_arm_rates_and_pair_comparisons():
    grids = {f.label: per_run(f, RESULTS / f.main / "summary.json") for f in PRETRAINED}
    gate = table("RESULTS.md", "| Arm | Atomic mean")
    pair = table("RESULTS.md", "| Arm | Inkling | Qwen | Gemma | SmolLM3 | Inkling − Qwen")
    for a, row, comparison in zip(ARMS, gate, pair, strict=True):
        assert row[0] == comparison[0] == a
        cells = [grids["Inkling"][a, s] for s in SEEDS]
        atomic = [100 * x["atomic_composed"] for x in cells]
        iid = [100 * x["iid.exact"] for x in cells]
        hits = {m: [count(g[a, s]["pair.exact"], 300) for s in SEEDS] for m, g in grids.items()}
        exact = mean(hits["Inkling"]) / 3
        assert list(map(float, row[1:5])) == pytest.approx([mean(atomic), mean(iid), min(iid), exact], abs=.005001)
        assert float(row[5]) == pytest.approx(mean(iid) - exact, abs=.000501)
        for cell, m in zip(comparison[1:5], ["Inkling", "Qwen", "Gemma", "SmolLM3"], strict=True):
            assert float(cell) == pytest.approx(mean(hits[m]) / 3, abs=.050001)
        x = [i - j for i, j in zip(hits["Inkling"], hits["Qwen"])]
        check_interval(comparison[5], [v / 3 for v in x], 1)
        assert numbers(comparison[6]) == [sum(v > 0 for v in x), sum(v < 0 for v in x), x.count(0)]


def test_printed_questions_and_separate_comparisons():
    q = read_json(FROZEN)["q1_q2"]["all"]
    metrics = ["name_wrong_gap_pp_PU", "field_gap_XL", "field_gap_d3_XL"]
    for row, key in zip(table("RESULTS.md", "| Measure | Inkling"), metrics, strict=True):
        for cell, group in zip(row[1:4], ["inkling", "open_mean", "inkling_minus_open_mean"], strict=True):
            check_interval(cell, q[group][key]["per_seed"], 2)
        diff = q["inkling_minus_open_mean"][key]
        assert float(row[4]) == pytest.approx(diff["signflip_p"], abs=.00005001)
        assert numbers(row[5]) == [diff[k] for k in ("n_pos", "n_neg", "n_zero")]
    post = read_json(POST)
    comparisons = table("RESULTS.md", "| Inkling minus | Q2 loss")
    assert {row[0].split()[0] for row in comparisons} == {"Qwen", "Gemma", "SmolLM3"}
    for row in comparisons:
        m = row[0].split()[0]
        for cell, k, digits in zip(row[1:4], ("q2", "q2_err_pp", "q1"), (2, 1, 1), strict=True):
            check_interval(cell, post["B"]["inkling_minus"][m][k]["per_seed"], digits)
        check_interval(row[4], post["A"]["inkling_minus"][m]["contrast_closure"]["per_seed"], 1)


def test_absolute_rates_and_successor_denominators():
    grid = {(r["model"], r["arm"], int(r["seed"])): r for r in cases("by_world.csv")}
    for a, row in zip(ARMS, table("RESULTS.md", "| Arm · trained / wrong"), strict=True):
        assert a == row[0]
        for m, cell in zip(["Inkling", "Qwen", "Gemma", "SmolLM3"], row[1:], strict=True):
            trained, other, unknown = [sum(int(grid[m, a, s][k]) for s in SEEDS)
                                       for k in ("trained", "other", "unknown")]
            assert numbers(cell) == [trained, trained + other + unknown]
    for row in table("RESULTS.md", "| Arm and split | Inkling errors"):
        a, split = row[0].lower().split(" · ")
        n = 600 if split == "iid" else 300
        errors = {m.label: [int(grid[m.label, a.upper(), s][split + "_wrong"]) for s in SEEDS]
                  for m in PRETRAINED}
        i = errors.pop("Inkling")
        total = [sum(v) for v in zip(*errors.values(), strict=True)]
        differences = [3 * x - y for x, y in zip(i, total)]
        assert numbers(row[1]) == [sum(i), n * 8]
        assert float(row[2]) == pytest.approx(100 * mean(i) / n, abs=.000501)
        assert float(row[3]) == pytest.approx(100 * mean(total) / (3 * n), abs=.000501)
        check_interval(row[4], [100 * x / (3 * n) for x in differences], 4 if n == 600 else 2)
        check_test(row, differences)


def test_field_counts_on_the_same_cases():
    fields = cases("fields.csv.gz")
    for row in table("RESULTS.md", "| Inkling arm and first junction"):
        a, split = row[0].split(" · ")
        group = [r for r in fields if r["arm"] == a and r["split"] == split.lower().replace("-", "_")]
        for cell, key in zip(row[1:3], ["reference_loss", "loss"]):
            check = mean(float(r[key]) for r in group)
            assert float(cell) == pytest.approx(check, abs=.5 * 10**-len(cell.split(".")[1]))
        for cell, key in zip(row[3:], ["greedy_error", "first_field"], strict=True):
            assert numbers(cell) == [sum(int(r[key]) for r in group), len(group)]
    subset = cases("role_cases.csv.gz")
    row = next(r for r in table("README.md", "| X answers |") if r[0] == "Inkling")
    for cell, split in zip(row[1:], ["atomic_only", "pair"], strict=True):
        group = [r for r in subset if r["split"] == split]
        changed = 0
        for r in group:
            target, got = r["target"].split(), r["generation"].split()
            if len(target) == len(got):
                changed += [j for j, (w, g) in enumerate(zip(target, got)) if w != g] == [13]
        assert numbers(cell) == [changed, len(group)]


def test_printed_depth_distributions_and_changes():
    depth = read_json(FROZEN)["q3_depth"]
    classes = ["exact", "stopped_early", "ran_long", "wrong_primitive", "field_or_wiring", "unparseable"]
    rows = table("RESULTS.md", "| Arm | Calls | Exact")
    assert len(rows) == 20
    for a, d, *cells in rows:
        totals = sum((Counter(w[d]) for w in depth["Inkling"][a]), Counter())
        assert list(map(int, cells)) == [totals[k] for k in classes]
    for row in table("RESULTS.md", "| Arm · calls | Inkling change"):
        a = row[0][0]
        d, e = map(str, map(int, numbers(row[0])))
        changes = {m: [s[e]["exact"] - s[d]["exact"] for s in model[a]] for m, model in depth.items()}
        inkling = changes.pop("Inkling")
        total = [sum(v) for v in zip(*changes.values(), strict=True)]
        differences = [3 * x - y for x, y in zip(inkling, total)]
        check_interval(row[1], inkling, 3 if a == "P" and d == "4" else 2)
        check_interval(row[2], [x / 3 for x in total], 2)
        check_interval(row[3], [x / 3 for x in differences], 2)
        check_test(row, differences)
    grid = per_run(INKLING, RESULTS / INKLING.main / "summary.json")
    for row in table("RESULTS.md", "| Inkling | Depth exact"):
        a = row[0]
        x, y = ([count(grid[a, s][k], 100) for s in SEEDS] for k in ("depth.d8", "depth_pair.d8"))
        assert numbers(row[1]) == [sum(x), 800] and numbers(row[2]) == [sum(y), 800]
        diff = [i - j for i, j in zip(x, y)]
        check_interval(row[3], diff, 2)
        check_test(row, diff)
