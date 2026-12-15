"""Reconcile Inkling with the published per-world counts, token losses and archived analyses.

Called from verify.py. Only the extractor needs the private run archive.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
from statistics import mean

from batch_a import FAMILIES, INKLING, RESULTS
from estimates import ARMS, CONTRASTS, close, count, interval, read_json, require
from review import check_cases

MODELS = [f.label for f in FAMILIES[:3]]
SEEDS = range(8)
POST = RESULTS / "inkling_posthoc_20261215c/posthoc.json"
FROZEN = RESULTS / INKLING.explore / "inkling_compare.json"
WARNING = ("config keys that differ beyond ['arm', 'attempt_dir', 'gpu_mem_cap_gb', 'seed']: "
           "['tinker_info', 'tinker_run_id']")


def reference(summary):
    """Translate the fourth summary to the original decision table's field names."""
    require(summary["model"] == INKLING.model and summary["coverage"] == "k2"
            and summary["n_runs"] == 32 and summary["seeds"] == list(SEEDS), "Inkling run grid")
    require(summary["problems"] == [WARNING] and summary["config_keys_that_vary"] == {
        "arm": 24, "seed": 28, "attempt_dir": 31, "tinker_info": 31, "tinker_run_id": 31,
    }, "Unexpected Inkling integrity warning")
    exact = summary["contrasts"]["exact"]
    criteria = summary["criteria_exact"]
    return {
        "gate_arm_means": summary["gate_passes_on_arm_means_95"],
        "gate_every_seed": summary["gate_passes_on_every_seed_95"],
        "relative_pair_error_reduction_X_to_U": criteria["relative_pair_error_reduction_X_to_U"],
        "closure_clears_bar": criteria["closure_at_least_10_and_ci_excludes_0"],
        "support_this_model": criteria["support_criteria_all_met_this_model"],
        "null_shape": criteria["null_shape_closure_under_5_and_ci_inside_pm10"],
        "wiring_share": criteria["wiring_share"],
        "gap_pp": {arm: exact["gap_pp"][arm]["mean"] for arm in ARMS},
        **{name: exact[f"{name} (gap {a} - gap {b})"] for name, (a, b) in CONTRASTS.items()},
    }


def check_estimate(values, row, label):
    """These tables have eight full-precision observations, including losses in nats."""
    require(len(values) == 8, label)
    for x, y in zip(values, row["per_seed"], strict=True):
        close(x, y, label)
    for x, y in zip(interval(values), [row["mean"], *row["ci95"]], strict=True):
        close(x, y, label)
    signs = (sum(x > 0 for x in values), sum(x < 0 for x in values), values.count(0))
    require(signs == (row["n_pos"], row["n_neg"], row["n_zero"]), f"{label} signs")
    # The archived comparison allows 1e-12 for equal floating-point tails.
    threshold = abs(sum(values)) - 1e-12
    tails = sum(abs(sum(v * s for v, s in zip(values, flip))) >= threshold
                for flip in product((-1, 1), repeat=8))
    close(tails / 256, row["signflip_p"], f"{label} p")


def differences(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def check_primary(grids, post):
    # Check all points and intervals used by Figures 5 and 6A.
    data = {}
    for m in ["Inkling", *MODELS]:
        gap = {}
        for arm in ARMS:
            rows = [grids[m][arm, s] for s in SEEDS]
            pair = [count(r["pair.exact"], 300) for r in rows]
            gap[arm] = [count(r["iid.exact"], 300) - n for r, n in zip(rows, pair)]
            scores = data[m, f"pair_acc_{arm}"] = [n / 3 for n in pair]
            check_estimate(scores, post["pair_acc"][m][arm], f"{m} {arm} Pair")
            check_estimate([n / 3 for n in gap[arm]], post["gap"][m][arm], f"{m} {arm} gap")
        for k, (a, b) in CONTRASTS.items():
            values = data[m, f"contrast_{k}"] = [n / 3 for n in differences(gap[a], gap[b])]
            check_estimate(values, post["contrast"][m][k], f"{m} {k}")
    for m in MODELS:
        for k, row in post["inkling_minus"][m].items():
            check_estimate(differences(data["Inkling", k], data[m, k]), row, f"Inkling vs {m} {k}")


def check_messages(grids, frozen, screen):
    rows = check_cases.read("inkling/messages.csv", "85261fd5456fa0521acbee94982ddadb9e6db0cb561ca5e6602d75c184bfe307")
    casefile = check_cases.HERE / "inkling/exceptions.json"
    require(sha256(casefile.read_bytes()).hexdigest() ==
            "96ccd0cc2d77c22e5e2a2d27213e4e3173823c4dac8969d5fac0bf5da0179d3a", "Reply exceptions")
    cases = read_json(casefile)
    sizes = dict(atomic=90, iid=300, pair=300, pair_d2=150, atomic_only=180, depth=500, depth_pair=500)
    remaining = set(product(SEEDS, ARMS, sizes))
    multi, incomplete = Counter(), Counter()
    for case in cases:
        key = case["seed"], case["arm"], case["split"]
        require(case["original_exact"] is False and case["original_error"]["cls"] == "unparseable", key)
        if case["messages"] is None:
            require(case["tokens"] == 132 and case["final_exact"] is None, key)
            incomplete[key] += 1
        else:
            require(len(case["messages"]) == 2 and case["final_exact"] is False
                    and case["final_error"]["cls"] == "wrong_primitive", key)
            require(" | ".join(x.strip() for x in case["messages"]) == case["target"].strip(), key)
            multi[key] += 1
    require(multi == {(7, "P", "atomic_only"): 4} and incomplete == {(0, "P", "depth_pair"): 1},
            "Unexpected message exceptions")
    flagged, buckets = Counter(), Counter()
    for row in rows:
        key = s, a, split = int(row["seed"]), row["arm"], row["split"]
        require(key in remaining, f"Unexpected or duplicate message cell {key}")
        remaining.remove(key)
        n = sizes[split]
        words = Counter({k: int(row[k]) for k in ("one_word", "two_words", "four_words", "boundary_only")})
        require(0 <= words.total() <= n and words["boundary_only"] == multi[key], key)
        flagged[a] += words.total()
        buckets.update(words)
        require(int(row["n"]) == int(row["header"]) == n and int(row["thinking"]) == 0
                and int(row["multiple"]) == multi[key] and int(row["unclosed"]) == incomplete[key]
                and int(row["complete_text"]) == n - incomplete[key], key)
        if split in ("iid", "pair", "atomic_only"):
            require(frozen["header"]["population_sizes"][f"{a} seed{s} {split}"] == f"{n}/{n}", key)
    require(not remaining and max(int(r["max_target"]) for r in rows) == 102, "Reply coverage")
    require(all(flagged[a] == screen[a]["with_foreign_words"] for a in ARMS), "Vocabulary screen")
    require(buckets == dict(one_word=308, two_words=23, four_words=1, boundary_only=4), "Unexpected words")
    require(sum(r["n_not_eos"] for r in grids["Inkling"].values()) == sum(incomplete.values()), "Stop count")
    require(all(frozen["header"][k] == v for k, v in frozen["all"].items()), "Header analysis mismatch")
    print("Inkling messages: 64,639 complete, 4 with two messages, 1 incomplete. No thinking markers.")
    print("Vocabulary screen, per reply:", dict(buckets))


def field_data(arms, greedy):
    rows = check_cases.read("inkling/fields.csv.gz", "d351b9ec438e72e86d6b55387aea093d690394dab0db771c7a366f2d36e761ca")
    groups, refs, seen = defaultdict(list), {}, set()
    for r in rows:
        key = int(r["seed"]), r["arm"], r["split"]
        item = key + (r["item"],)
        ref = key[:2] + (r["reference"],)
        value = float(r["reference_loss"])
        require(item not in seen and refs.setdefault(ref, value) == value, "Inkling field match")
        seen.add(item)
        groups[key].append(r)
    require(len(groups) == 32 and len(seen) == 3552, "Inkling field grid")
    adjusted = {}
    for s, a in product(SEEDS, "XL"):
        row = arms[str(s)][a]
        for split, size in (("atomic_only", 72), ("pair", 150)):
            cases = groups[s, a, split]
            require(len(cases) == size == row["n"][split + "_transfer"], "Field denominator")
            error = mean(int(r["greedy_error"]) for r in cases)
            close(100 * error, greedy[s][a][split], "Greedy field error")
            for suffix, cut in [("", cases), ("_d3", [r for r in cases if r["depth"] == "3"])]:
                metric = split + "_transfer" + suffix
                require(len(cut) == row["n"][metric], "Depth restriction")
                loss = mean(float(r["loss"]) - float(r["reference_loss"]) for r in cut)
                close(loss, row[metric], metric)
                adjusted[s, a, split + suffix] = loss
    for arm in "XL":
        for split in ("atomic_only", "pair"):
            cases = [r for s in SEEDS for r in groups[s, arm, split]]
            single = mean(float(r["reference_loss"]) for r in cases)
            chain = mean(float(r["loss"]) for r in cases)
            greedy_n = sum(int(r["greedy_error"]) for r in cases)
            first_n = sum(int(r["first_field"]) for r in cases)
            print(f"Inkling {arm} {split} field  {single:.6g} to {chain:.6g} nats"
                  f"  greedy {greedy_n}/{len(cases)}  generated first {first_n}/{len(cases)}")
    return adjusted


def check_questions(q, post):
    cells = check_cases.read("inkling/by_world.csv", "a9dc13c478f3fdd0faefd68d9c7a0f448c69459bf881a7035a397a331c18ae28")
    base = RESULTS / "independent_audit_20261212/architecture/seeds.csv"
    with base.open(encoding="utf8", newline="") as f:
        old = {(r["model"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    fields = field_data(q["per_arm"], post["q2_err_parts"]["Inkling"])
    cost, gaps, successor = {}, {}, defaultdict(Counter)
    for row in cells:
        key = m, s, a = row["model"], int(row["seed"]), row["arm"]
        require(key not in gaps, f"Duplicate cell {key}")
        names = Counter({k: int(row[k]) for k in ("trained", "other", "unknown", "correct",
                                                  "earlier", "stopped", "unparsed")})
        require(names.total() == 300 and min(names.values()) >= 0, "Pair outcome partition")
        successor[m, a].update(names)
        gaps[key] = (2 * int(row["pair_wrong"]) - int(row["iid_wrong"])) / 6
        if m == "Inkling":
            raw = q["per_arm"][str(s)][a]
            for split, size in (("iid", 600), ("pair", 300)):
                close(int(row[split + "_wrong"]) / size, raw[split + "_name_wrong"], "Name error")
        else:
            raw = old[key]
        close(gaps[key], float(raw["name_wrong_gap_pp"]), f"{key} name gap")
        if a in "XL":
            # Keep this bounded sensitivity check separate from the matched loss.
            rates = post["q2_err_parts"][m][s][a]
            if m != "Inkling":
                for split in ("atomic_only", "pair"):
                    close(rates[split], 100 * float(raw[split + "_wrong"]), f"{key} greedy error")
            cost[m, s, a, "_err"] = rates["atomic_only"] - rates["pair"]
            for suffix in ("", "_d3"):
                k = "field_gap" + suffix
                cost[m, s, a, suffix] = (fields[s, a, "atomic_only" + suffix] - fields[s, a, "pair" + suffix]
                                         if m == "Inkling" else float(raw[k]))
                close(cost[m, s, a, suffix], float(raw[k]), f"{key} {k}")

    require(len(gaps) == 128, "Expected four models and 32 cells each")
    ink = {a: Counter() for a in ARMS}
    for row in cells:
        if row["model"] == "Inkling":
            ink[row["arm"]].update({k: int(row[k]) for k in ("iid_wrong", "pair_wrong", "first_exact")})
    for a, totals in ink.items():
        print(f"Inkling {a} correct-prefix name errors  IID {totals['iid_wrong']}/4800"
              f"  Pair {totals['pair_wrong']}/2400  atomic-only first exact {totals['first_exact']}/576")
    for m in ["Inkling", *MODELS]:
        print(m, "trained substitutes among wrong names", end="")
        for a in ARMS:
            c = successor[m, a]
            print(f"  {a} {c['trained']}/{c['trained'] + c['other'] + c['unknown']}", end="")
        print()

    for short, metric, suffix in [("q1", "name_wrong_gap_pp_PU", None), ("q2", "field_gap_XL", ""),
                                  ("q2_d3", "field_gap_d3_XL", "_d3"), ("q2_err_pp", None, "_err")]:
        values = {}
        for m in ["Inkling", *MODELS]:
            if short == "q1":
                values[m] = [gaps[m, s, "P"] - gaps[m, s, "U"] for s in SEEDS]
            else:
                values[m] = [cost[m, s, "X", suffix] - cost[m, s, "L", suffix] for s in SEEDS]
            if short != "q2_d3":
                check_estimate(values[m], post["per_model"][m][short], f"{m} {short}")
                if m != "Inkling":
                    check_estimate(differences(values["Inkling"], values[m]), post["inkling_minus"][m][short],
                                   f"{short} vs {m}")
        if metric is None:  # Greedy sensitivity was added after the frozen comparison.
            continue
        comparison = [mean(values[m][s] for m in MODELS) for s in SEEDS]
        diff = differences(values["Inkling"], comparison)
        for k, x in [("inkling", values["Inkling"]), ("open_mean", comparison), ("inkling_minus_open_mean", diff)]:
            check_estimate(x, q[k][metric], f"{metric} {k}")
        print(f"{short}   Inkling {mean(values['Inkling']):+.4f}   paired difference {mean(diff):+.4f}")
    print("Q1 below the comparison mean in", q["inkling_minus_open_mean"]["name_wrong_gap_pp_PU"]["n_neg"], "of 8")
    print("Q2 positive within Inkling in", q["inkling"]["field_gap_XL"]["n_pos"], "of 8")


def check_eight_call_fields(tables):
    rows = check_cases.read("inkling/depth8_X.csv.gz",
                            "8d0455672791f2d70e30eca1faaccd1e721b20288cbc4e5334926c6066a9167e")
    require(len(rows) == len({(r["seed"], r["item"]) for r in rows}) == 800, "Depth X cases")
    totals, own, isolated = defaultdict(Counter), 0, 0
    for row in rows:
        want, got = row["target"].split(), row["generation"].split()
        first = row["first"]
        require((want == got) == (first == "exact"), row["item"])
        c = totals[int(row["seed"])]
        c["n"] += 1
        c["exact"] += want == got
        if first == "wrong_return_field":
            c["field_or_wiring"] += 1
        if first.startswith("wrong_prev_out_"):
            c["field_or_wiring"] += 1
            # X reads the previous field at word 9s + 4 (zero-based). The next
            # call, or the return after call eight, gives the current output.
            step = int(row["step"])
            pos = 9 * step + 4
            require(1 <= step <= 7 and got[:pos] == want[:pos] and got[pos] != want[pos], row["item"])
            current = want[pos + 9] if step < 7 else want[-1]
            require((got[pos] == current) == (first == "wrong_prev_out_own"), row["item"])
            if got[pos] == current:
                own += 1
                isolated += got[pos + 1:] == want[pos + 1:]
    for s in SEEDS:
        require(all(totals[s][k] == tables[s]["8"].get(k, 0) for k in ("n", "exact", "field_or_wiring")),
                "Depth X first errors")
    print(f"Eight-call X: {own} first errors use the current output, {isolated} as the sole change.")


def check_limits(grids):
    rows = check_cases.read("inkling/limits.csv.gz",
                            "57440e90788e606ba5466d17a53b9a7d0c5adf4f61046fd088da0ac2dac5f2e5")
    by_run, totals, keys = Counter(), Counter(), set()
    extra = []
    for row in rows:
        key = row["model"], row["arm"], int(row["seed"])
        item = key + (row["split"], row["item"])
        require(item not in keys and row["split"] in ("depth", "depth_pair"), item)
        require(int(row["tokens"]) == (132 if key[0] == "Inkling" else 128)
                and row["first"] == "unparseable", item)
        keys.add(item)
        by_run[key] += 1
        totals[key[0], row["split"]] += 1
        extra.append(int(row["generated_words"]) - int(row["target_words"]))
    require(by_run == Counter({(m, a, s): grids[m][a, s]["n_not_eos"]
                               for m in ["Inkling", *MODELS] for a, s in product(ARMS, SEEDS)}),
            "Generation limit counts")
    require(len(rows) == 1117 and min(extra) == 22, "Generation limit lengths")
    print("At limit and already longer than target:", dict(totals))


def check_depth(grids, depth):
    check_limits(grids)
    check_eight_call_fields(depth["Inkling"]["X"])
    require(set(depth) == {"Inkling", *MODELS}, "Depth families")
    for model, arms in depth.items():
        for arm in ARMS:
            for s, table in zip(SEEDS, arms[arm], strict=True):
                run = grids[model][arm, s]
                for d in range(4, 9):
                    row = table[str(d)]
                    require(row["n"] == sum(v for k, v in row.items() if k != "n") == 100
                            and row["exact"] == count(run[f"depth.d{d}"], 100),
                            f"Depth breakdown {model} {arm} {s} {d}")
    scores = grids["Inkling"]
    for arm in ARMS:
        gaps = [count(scores[arm, s]["depth.d8"], 100) - count(scores[arm, s]["depth_pair.d8"], 100)
                for s in SEEDS]
        m, lo, hi = interval(gaps)
        print(f"Depth minus Depth + Pair at eight calls  {arm} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] points")
    lx = [count(scores["L", s]["depth.d8"], 100) - count(scores["X", s]["depth.d8"], 100)
          for s in SEEDS]
    m, lo, hi = interval(lx)
    print(f"Eight-call Depth exact L minus X  {m:+.2f} [{lo:+.2f}, {hi:+.2f}] points"
          f"  positive in {sum(x > 0 for x in lx)} of 8")


def check(grids):
    frozen, post = read_json(FROZEN), read_json(POST)
    digest = sha256((RESULTS.parent / "inkling_compare.py").read_bytes()).hexdigest()
    require(post["frozen_script_sha256"] == digest, "Frozen comparison digest")
    for suffix, keys in [("", "ABCDE"), ("b", "ABCDEF")]:
        earlier = read_json(RESULTS / f"inkling_posthoc_20261215{suffix}/posthoc.json")
        require(all(earlier[k] == post[k] for k in keys), "Post hoc history")
    check_primary(grids, post["A"])
    check_messages(grids, frozen["q1_q2"], post["F"])
    check_questions(frozen["q1_q2"]["all"], post["B"])
    check_depth(grids, frozen["q3_depth"])
