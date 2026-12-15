"""Recount the supplied synthetic examples with just Python 3.11+.

This is a reviewer-created, post hoc audit. It does not run an LM, fit a probe,
or change the study's decision rule.
"""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, expected):
    path = HERE / name
    check(sha256(path.read_bytes()).hexdigest() == expected, f"{name} digest differs")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def roles():
    rows = read("role_cases.csv.gz", "f3ff7f6079ca96fd6e5f3b9f532457e9018f0be060175db76dd45b852f597f08")
    rows += read("inkling/role_cases.csv.gz", "9f9f3692f57f9a36f3d22835c44e6dad1ce9993db4b52e8cd2ac697851c99456")
    example = json.loads((HERE / "example.json").read_bytes())
    single, chain = example["single"], example["chain"]
    check(single["generated_X"].split() == single["targets"]["X"].split(), "Standalone generation")
    check(all(single[k] == chain[k][:1] for k in ("prog", "phr")), "First instruction changed")
    check([(p["name"], p["output"], p["count"]) for p in example["training_predecessors"]] ==
          [("munep", "welad", 55), ("posof", "gutuj", 90)], "Training predecessors")
    families = ["qwen3.5-2b-base", "gemma-4-e2b", "smollm3-3b-base", "inkling-2-mini"]
    design = {"atomic_only": 36, "pair": 150}
    by_world = defaultdict(Counter)
    unique = set()
    shared = {}
    for r in rows:
        model, world, split, item = r["model"], int(r["world"]), r["split"], r["item"]
        key = model, world, split, item
        check(key not in unique, "duplicate item")
        unique.add(key)
        target, answer = r["target"].split(), r["generation"].split()
        check(shared.setdefault((world, split, item), target) == target, "unequal targets")
        # A depth-three X program has the first cross-step output field at word 14 (one-based).
        check(target[11:13] == ["@", "."] and target.count(";") == 3 and target[14] == ")", "X syntax")
        field_only = (len(target) == len(answer) and target[13] != answer[13]
                      and target[:13] == answer[:13] and target[14:] == answer[14:])
        by_world[model, world, split].update(n=1, missed=int(target != answer), isolated=int(field_only))
    check(len(by_world) == 64 and len(unique) == 5952 and len(shared) == 1488, "unexpected field slice")
    case = next(r for r in rows if r["model"] == families[0] and r["world"] == "0"
                and r["split"] == "atomic_only" and r["item"] == chain["id"])
    check(case["target"] == chain["targets"]["X"] and case["generation"] == chain["generated_X"],
          "Example absent from case table")
    changes = [(i, a, b) for i, (a, b) in enumerate(zip(case["target"].split(), case["generation"].split(),
                                                        strict=True)) if a != b]
    check(changes == [(13, "ribet", "welad")], "Expected a single field substitution")
    for split in design:
        print(f"\n{split}   isolated wrong field / all rows   (any error)")
        total = Counter()
        counts_expected = (26, 108, 26, 25) if split == "atomic_only" else (0, 1, 0, 1)
        for model, expected in zip(families, counts_expected, strict=True):
            group = Counter()
            for s in range(8):
                counts = by_world[model, s, split]
                check(counts["n"] == design[split], "missing model or world")
                group += counts
            print(f"  {model:18s} {group['isolated']:3d} / {group['n']:4d}   ({group['missed']:3d})")
            check(group["isolated"] == expected, f"{model} {split} word count")
            total += group
        print(f"  {'pooled':18s} {total['isolated']:3d} / {total['n']:4d}   ({total['missed']:3d})")
        check(total["isolated"] == (185 if split == "atomic_only" else 2), "unexpected word count")


def probes():
    rows = read("qwen_L_probe_cases.csv.gz", "6bd3b639c801b06a54024e23231b6b2cbf819dc42b30c1d1af2841318a4ba406")
    seen, grouped = set(), defaultdict(Counter)
    for r in rows:
        world = int(r["world"])
        check((world, r["item"]) not in seen, "duplicate probe row")
        seen.add((world, r["item"]))
        requested = r["requested"]
        trained = {r["trained_1"], r["trained_2"]}
        check(len(trained) == 2 and requested not in trained, "not a held-out pair")
        missed = r["emitted"] != requested
        mid = r["probe18"] == requested
        end = r["probe24"] == requested
        grouped[world, missed].update(n=1, both=int(mid and end), mid_only=int(mid and not end),
                                      end_only=int(end and not mid), neither=int(not mid and not end),
                                      trained=int(mid and r["probe24"] in trained),
                                      emitted=int(mid and not end and r["probe24"] == r["emitted"]),
                                      label_absent=int(r["label_in_probe_training"] == "0"))
    check(len(seen) == 800, "probe subset size")
    print("\nQwen L, held-out junctions. Both probes target the same requested name.")
    print("                   n   both    18 only    24 only    neither")
    for missed in (True, False):
        pool = Counter()
        for s in range(8):
            check(grouped[s, True]["n"] + grouped[s, False]["n"] == 100, "world size")
            pool += grouped[s, missed]
        name = "model wrong" if missed else "model right"
        print(f"  {name:13s} {pool['n']:4d}   {pool['both']:4d}     {pool['mid_only']:4d}"
              f"       {pool['end_only']:4d}       {pool['neither']:4d}")
        if missed:
            failure = pool
        else:
            check((pool["both"], pool["mid_only"], pool["end_only"], pool["neither"]) == (537, 25, 5, 70),
                  "incorrect counts on model successes")
    check((failure["both"], failure["mid_only"], failure["end_only"], failure["neither"]) == (90, 50, 1, 22),
          "incorrect paired probe counts")
    print(f"On {failure['mid_only']} misses where only the layer-18 probe was right, the final probe")
    print(f"picked a trained successor {failure['trained']} times and matched the emitted name {failure['emitted']} times.")
    print(f"In {failure['label_absent']} missed cases, the requested label was absent from the probe fit.")
    check((failure["trained"], failure["emitted"], failure["label_absent"]) == (48, 42, 12),
          "incorrect destination counts")
    print("Counts are descriptive. World is the replication unit.")
    return grouped


if __name__ == "__main__":
    roles()
    probes()
