"""Offline check of the published research note. Python 3.11+, standard library.

Use the per-run rates for the primary estimates, then check the post hoc
observations against the case extracts. Never search for a latest run.
"""
from collections import Counter, defaultdict
import csv
import json
from statistics import mean

from batch_a import FAMILIES, INKLING, RESULTS, per_run, select
from estimates import ARMS, CONTRASTS, close, count, flip_p, interval, read_json, require
from review import check_cases
import verify_archive
import verify_inkling


def verdict(eligible):
    """Each entry is (meets support criteria, meets null criteria) for a gated family."""
    if sum(support for support, _ in eligible) >= 3:
        return "substantial support"
    if len(eligible) >= 3 and all(null for _, null in eligible):
        return "null"
    return "inconclusive"


def primary():
    archived = read_json(RESULTS / "decision_20261212/decision.json")
    original, eligible, strict = {}, {}, {}
    grids, contrasts = {}, {}
    paths = select()
    paths[INKLING] = RESULTS / INKLING.main / "summary.json"
    for family, path in paths.items():
        model, n = family.label, family.worlds
        grid = grids[model] = per_run(family, path)
        ref = (verify_inkling.reference(read_json(path)) if family == INKLING
               else archived["models"][family.model])
        gate = True
        every = True
        gaps, errors = {}, {}
        for a in ARMS:
            group = [grid[a, s] for s in range(n)]
            for row in group:
                require(row["n_atomic_composed"] == 81 and row["n_atomic_only_d1"] == 9,
                        f"{model} unexpected atomic design")
                require(row["atomic_only_d1_all_correct"], f"{model} secondary gate failed")
            for metric, size in [("atomic_composed", 81), ("iid.exact", 300)]:
                rates = [count(r[metric], size) / size for r in group]
                gate &= mean(rates) >= .95
                every &= min(rates) >= .95
            pair = [count(r["pair.exact"], 300) for r in group]
            errors[a] = 300 * n - sum(pair)
            gaps[a] = [count(r["iid.exact"], 300) - p for r, p in zip(group, pair)]
            close(mean(gaps[a]) / 3, ref["gap_pp"][a], f"{model} gap {a}")
        require(gate == ref["gate_arm_means"] and every == ref["gate_every_seed"], f"{model} gate")
        print(f"\n{model}  n={n}  gate by arm mean={gate}  every run={every}")
        stats = {}
        for label, (i, j) in CONTRASTS.items():
            diffs = [x - y for x, y in zip(gaps[i], gaps[j])]
            contrasts[model, label] = [x / 3 for x in diffs]
            m, lo, hi = stats[label] = interval(contrasts[model, label])
            p = flip_p(diffs)
            pos = sum(x > 0 for x in diffs)
            neg = sum(x < 0 for x in diffs)
            counts = pos, neg, n - pos - neg
            recorded = ref[label]
            vector = (recorded["mean"], *recorded["ci95"], recorded["signflip_p"])
            for actual, expected in zip((m, lo, hi, p), vector, strict=True):
                close(actual, expected, f"{model} {label}")
            print(f"  {label:11s} {m:+7.3f} [{lo:+7.3f}, {hi:+7.3f}]   p={p:.6f}   +/-/tie {counts}")
            recorded_signs = tuple(recorded[k] for k in ("n_pos", "n_neg", "n_zero"))
            if counts != recorded_signs:
                print(f"    Sign-count difference. The archived row gives {recorded_signs}.")
                require((model, label, counts, recorded_signs) == ("Gemma", "closure", (5, 1, 2), (5, 2, 1)),
                        "unexpected sign-count difference")
        reduction = (errors["X"] - errors["U"]) / errors["X"]
        close(reduction, ref["relative_pair_error_reduction_X_to_U"], f"{model} reduction")
        print(f"  Pair errors, X to U: {errors['X']} to {errors['U']} ({reduction:.1%} reduction)")
        if model == "Scratch":
            continue
        m, lo, hi = stats["closure"]
        w, wl, wh = stats["wiring"]
        clears_bar = m >= 10 and lo > 0
        support = clears_bar and reduction >= .25 and (wl > 0 or wh < 0) and w / m >= 2 / 3
        null = abs(m) < 5 and lo > -10 and hi < 10
        require((clears_bar, gate and support, null) ==
                (ref["closure_clears_bar"], ref["support_this_model"], ref["null_shape"]),
                f"{model} decision criteria")
        if clears_bar:
            close(w / m, ref["wiring_share"], f"{model} wiring share")
            print(f"  Wiring share at the point estimates: {w / m:.1%}. Full support criteria met: {support}")
        if gate:
            eligible[model] = support, null
            if family != INKLING:
                original[model] = support, null
        if every:
            strict[model] = support, null
    require(verdict(original.values()) == archived["verdict_three_open_models_provisional_on_inkling"],
            "Three-family verdict")
    require(len(original) == 3 and len(eligible) == 4 and strict.keys() == eligible.keys() - {"Gemma"},
            "Pretrained gate membership")
    require(verdict(eligible.values()) == verdict(strict.values()) == "inconclusive", "Four-family verdict")
    print("\nFour pretrained families pass on arm means. Three pass on every run.")
    print("Models meeting the null criteria:", ", ".join(k for k, (_, null) in eligible.items() if null))
    for label in ("closure", "brevity"):
        pooled = [mean(contrasts[m, label][s] for m in original) for s in range(8)]
        m, lo, hi = interval(pooled)
        print(f"Original three-family {label}, averaged within world  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return grids


def field_rows():
    fields = check_cases.read("field_pairs.csv.gz",
                              "51188e0514c6624fab6afc6fd791fec4bfba1fdb2de652667fd90d9fdfa8b2e4")
    losses, matches, seen = defaultdict(list), {}, set()
    for row in fields:
        group = row["model"], int(row["seed"]), row["arm"], row["split"]
        key = group + (row["item"],)
        require(key not in seen, "Duplicate field observation")
        seen.add(key)
        reference = group[:3] + (row["reference"],)
        value = float(row["reference_loss"])
        require(matches.setdefault(reference, value) == value, "Inconsistent standalone loss")
        losses[group].append((float(row["loss"]), value))
    require(len(seen) == 19536 and len(losses) == 176, "Field observation grid")
    return losses


def check_summary(vector, row):
    for actual, expected in zip(vector, json.loads(row["per_seed"]), strict=True):
        close(actual, expected, row["metric"])
    for actual, expected in zip(interval(vector), (float(row["mean"]), *json.loads(row["ci95"])), strict=True):
        close(actual, expected, row["metric"])


def secondary():
    cuts = read_json(RESULTS / "decision_20261212/secondary_cuts.json")
    arch = RESULTS / "independent_audit_20261212/architecture"
    with (arch / "seeds.csv").open(encoding="utf8", newline="") as f:
        grid = {(r["model"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    with (arch / "summary.csv").open(encoding="utf8", newline="") as f:
        ref = {(r["model"], r["metric"]): r for r in csv.DictReader(f)}
    first = check_cases.read("first_by_world.csv",
                             "f3d805259a48224440cd48102e929f8be97992a58260e9da89704a40ce6d40bd")
    by_key = {(r["model"], int(r["seed"]), r["arm"]): r for r in first}
    require(len(first) == len(grid) == 176 and by_key.keys() == grid.keys(), "Atomic-only grid")
    counts = check_cases.read("name_counts.csv",
                              "e78846aa588911526818f7e68ab103f260dab0df18d2c3e4e773a639a5d021a9")
    names = {(r["model"], int(r["seed"]), r["arm"]): r for r in counts}
    require(len(counts) == 176 and names.keys() == grid.keys(), "Correct-prefix grid")
    fields = field_rows()
    pooled = Counter()
    penalties = []
    print("\nAtomic-only first and correct-prefix measures. Field losses in nats, name gaps in points.")
    for family in FAMILIES:
        model, n = family.label, family.worlds
        errors = cuts[model.lower()]["atomic_only_first_error"]["atomic_only, primitive first"]
        gaps, adjusted = {}, {}
        for arm in ARMS:
            totals = Counter()
            for s in range(n):
                key = model, s, arm
                row = by_key[key]
                require(int(row["n"]) == 72, f"Wrong denominator for {key}")
                totals.update(n=72, failed=72 - int(row["exact"]), field=int(row["field_first"]))
                data = grid[key]
                iid = int(names[key]["iid_wrong"])
                pair = int(names[key]["pair_wrong"])
                close(iid / 600, float(data["iid_name_wrong"]), f"{key} IID name error")
                close(pair / 300, float(data["pair_name_wrong"]), f"{key} Pair name error")
                gaps[s, arm] = (2 * pair - iid) / 6
                close(gaps[s, arm], float(data["name_wrong_gap_pp"]), f"{key} name gap")
                if arm in "LX":
                    transfer = {}
                    for split, size in (("atomic_only", 72), ("pair", 150)):
                        cases = fields[key + (split,)]
                        require(len(cases) == size, f"{key} {split} field count")
                        used, single = map(mean, zip(*cases))
                        close(used, float(data[f"{split}_out"]), f"{key} {split} first output")
                        close(single, float(data[f"{split}_return"]), f"{key} {split} standalone")
                        transfer[split] = used - single
                    adjusted[s, arm] = transfer["atomic_only"] - transfer["pair"]
            expected = errors[arm]
            require((totals["n"], totals["failed"], totals["field"]) ==
                    (expected["n_items"], expected["n_fail"], expected["first_error_field_or_wiring"]),
                    f"{model} {arm} first errors")
            if model != "Scratch":
                pooled[arm] += totals["n"] - totals["failed"]
        excess = [adjusted[s, "X"] - adjusted[s, "L"] for s in range(n)]
        pipe = [gaps[s, "P"] - gaps[s, "U"] for s in range(n)]
        check_summary(excess, ref[model, "field_gap_XL"])
        check_summary(pipe, ref[model, "name_wrong_gap_pp_PU"])
        if model != "Scratch":
            penalties.append(pipe)
        used, single = map(mean, zip(*(v for s in range(n) for v in fields[model, s, "X", "atomic_only"])))
        print(f"{model:9s} X field-first {errors['X']['first_error_field_or_wiring']}/{errors['X']['n_fail']} failures"
              f"   standalone {single:.5g}   predecessor {used:.5g}   adjusted X-L {mean(excess):+.6g}"
              f"   positive {sum(x > 0 for x in excess)}/{n}   name P-U {mean(pipe):+.3f}")
    print("Original three-family exact counts out of 1,728:", dict(pooled))
    pooled_pipe = list(map(mean, zip(*penalties, strict=True)))
    check_summary(pooled_pipe, ref["Pretrained", "name_wrong_gap_pp_PU"])
    m, lo, hi = interval(pooled_pipe)
    print(f"Original three-family correct-prefix name P-U, averaged within world  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def probe_agreement(paired):
    path = RESULTS / FAMILIES[0].explore / "probes_L.jsonl"
    rows = [json.loads(x) for x in path.read_bytes().splitlines()]
    for layer, column in ((18, "mid_only"), (24, "end_only")):
        selected = [r for r in rows if r["layer"] == layer]
        require(len(selected) == 8 and {r["seed"] for r in selected} == set(range(8)), "Probe worlds")
        for row in selected:
            for missed, outcome in ((True, "wrong"), (False, "right")):
                group = paired[row["seed"], missed]
                wrong = row["n_heldout_model_wrong"]
                require(group["n"] == (wrong if missed else 100 - wrong), "Probe denominator")
                k = count(row[f"A_heldout_when_model_{outcome}"], group["n"])
                require(k == group["both"] + group[column], "Matched predictions vs published accuracy")


def main():
    grids = primary()
    secondary()
    check_cases.roles()
    probe_agreement(check_cases.probes())
    verify_inkling.check(grids)
    verify_archive.verify()
    print("\nBatch A and Inkling verified (208 runs). PLAN verdict: inconclusive.")


if __name__ == "__main__":
    main()
