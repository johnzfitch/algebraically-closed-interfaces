"""Build the public example tables from retained Batch A inputs, with no model calls.

Requires the study archive plus the independent Qwen probe fits, not needed for
the offline checks. Paths come from the fixed release manifest. Inkling is absent.
"""
import argparse
from collections import Counter
import csv
import gzip
import io
import json
import os
from pathlib import Path

import numpy as np

from batch_a import per_run, select

FIELDS = {"wrong_in_field", "wrong_own_out_field", "wrong_prev_out_trained_pred",
          "wrong_prev_out_own", "wrong_prev_out_other", "wrong_return_field", "wrong_reference"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def store(path, data):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("xb") as f:
        f.write(data)
    os.replace(temp, path)


def write(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode()
    if path.suffix == ".gz":
        stream = io.BytesIO()
        with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=9, mtime=0) as f:
            f.write(data)
        data = stream.getvalue()
    store(path, data)


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def example(base, world, folder):
    """Keep the individual example in the text readable without a CSV viewer."""
    root = base / "k2"

    def lookup(split, item):
        task = next(x for x in lines(root / f"test_{split}.jsonl") if x["id"] == item)
        answer = next(x for x in lines(folder / f"{split}.jsonl") if x["id"] == item)
        require(answer["gen_source"] == "generated", item)
        return {**task, "generated_X": answer["gen_text"]}

    single = lookup("atomic", "atomic-09-2")
    chain = lookup("atomic_only", "atomonly-0072")
    require(all(single[k] == chain[k][:1] for k in ("prog", "phr")), "Unmatched instruction")
    second = chain["prog"][1]
    edges = Counter()
    for task in lines(root / "train_n2000.jsonl"):
        prog = task["prog"]
        edges.update(zip(prog, prog[1:]))
    preds = [{"name": world["prim_names"][p], "output": world["out_fields"][p], "count": n}
             for (p, q), n in sorted(edges.items()) if q == second]
    require(len(preds) == 2 and edges[chain["prog"][0], second] == 0, "Training predecessors")
    return dict(model="Qwen", world=0, single=single, chain=chain, training_predecessors=preds,
                four_interfaces=lookup("iid", "iid-0000"))


def name_errors(folder, base, arm):
    """Count names with at least one non-argmax target subtoken, under the correct prefix."""
    result = {}
    for split in ("iid", "pair"):
        tasks = lines(base / "k2" / f"test_{split}.jsonl")
        with np.load(folder / f"{split}.npz", allow_pickle=False) as z:
            offsets, words = z["item_offsets"], z["word_index"]
            wrong = z["target_ids"] != z["argmax_ids"]
            seen = errors = 0
            for task, start, stop in zip(tasks, offsets[:-1], offsets[1:], strict=True):
                calls = (1, 2) if split == "iid" else (task["heldout_pos"][0] + 1,)
                for h in calls:
                    index = {"L": 9 * h, "U": 9 * h - 2, "X": 9 * h - 2, "P": 2 * h}[arm]
                    mask = words[start:stop] == index
                    require(mask.any(), task["id"])
                    seen += 1
                    errors += int(wrong[start:stop][mask].any())
            require(seen == (600 if split == "iid" else 300), split)
            result[split + "_wrong"] = errors
    return result


def word_losses(path, index):
    with np.load(path, allow_pickle=False) as z:
        offsets, words = z["item_offsets"], z["word_index"]
        ids, logp = z["target_ids"], z["target_logprob"]
        values = []
        for start, end in zip(offsets[:-1], offsets[1:]):
            at = np.flatnonzero(words[start:end] == index) + start
            require(len(at) and np.all(np.diff(at) == 1), f"Missing word {index} in {path}")
            values.append((ids[at].tolist(), -sum(logp[at].tolist())))
        return values


def probes(fits, world, seed, tasks, answers):
    folder = fits / "Qwen" / f"L{seed}"
    meta = json.loads((folder / "positions.json").read_bytes())
    n = meta["iid_train_rows"]
    train = set(meta["labels"][:n])
    names = world["prim_names"]
    graph = world["trained_pairs"]["k2"]
    pairs = {x["id"]: (x, y) for x, y in zip(tasks, answers, strict=True)}
    with np.load(folder / "18.npz") as a, np.load(folder / "24.npz") as b:
        predictions = zip(meta["keys"][n:], a["pred"], b["pred"], strict=True)
        for (item, pos), mid, end in predictions:
            task, answer = pairs[item]
            prev, target = task["prog"][pos - 1:pos + 1]
            successors = sorted(names[j] for i, j in graph if i == prev)
            got = answer["gen_text"].split()
            slot = 9 * pos
            require(task["heldout_pos"] == [pos - 1] and answer["id"] == item
                    and got[:slot] == task["targets"]["L"].split()[:slot], item)
            yield dict(world=seed, item=item, call=pos + 1, predecessor=names[prev],
                       trained_1=successors[0], trained_2=successors[1], requested=names[target],
                       emitted=got[slot], probe18=names[mid], probe24=names[end],
                       label_in_probe_training=int(target in train))


def extract(study, fits, out):
    roles, decoded, first, fields, names = [], [], [], [], []
    for family, summary in select().items():
        for (arm, seed), row in per_run(family, summary).items():
            base = study / "data" / "exp1" / f"seed{seed}"
            world = json.loads((base / "world.json").read_bytes())
            run = study / row["attempt"].replace("\\", "/")
            require(run.resolve().is_relative_to((study / "runs/exp1/main" / family.model).resolve()), "run path")
            step = json.loads((run / "done.json").read_bytes())["steps"]
            folder = run / "eval" / f"step_{step:06d}"
            if family.label == "Qwen" and seed == 0 and arm == "X":
                case = example(base, world, folder)
            names.append(dict(model=family.label, seed=seed, arm=arm, **name_errors(folder, base, arm)))
            if arm in "LX":
                atomic = lines(base / "k2/test_atomic.jsonl")
                ref = word_losses(folder / "atomic.npz", 7 if arm == "L" else 10)
                single = {(t["prog"][0], t["phr"][0]): (t["id"], word)
                          for t, word in zip(atomic, ref, strict=True)}
            for split in ("atomic_only", "pair"):
                tasks = lines(base / "k2" / f"test_{split}.jsonl")
                answers = lines(folder / f"{split}.jsonl")
                if arm in "LX":
                    loss = word_losses(folder / f"{split}.npz", 7 if arm == "L" else 13)
                    require(len(loss) == len(tasks), split)
                if family.label == "Qwen" and arm == "L" and split == "pair":
                    decoded.extend(probes(fits, world, seed, tasks, answers))
                counts = Counter()
                for i, (task, gen) in enumerate(zip(tasks, answers, strict=True)):
                    require(task["id"] == gen["id"] and gen["gen_source"] == "generated", split)
                    if split == "atomic_only":
                        if task["atomic_pos"] != [0]:
                            continue
                        counts["n"] += 1
                        counts["exact"] += task["targets"][arm].split() == gen["gen_text"].split()
                        counts["field_first"] += (gen["first_error"] or {}).get("cls") in FIELDS
                    elif task["heldout_pos"] != [0]:
                        continue
                    if arm in "LX":
                        item, (ref_ids, ref_nll) = single[task["prog"][0], task["phr"][0]]
                        ids, nll = loss[i]
                        require(ids == ref_ids, task["id"])
                        fields.append(dict(model=family.label, seed=seed, arm=arm, split=split,
                                           item=task["id"], reference=item, loss=nll, reference_loss=ref_nll))
                    if arm == "X" and family.label != "Scratch" and task["depth"] == 3:
                        require(task["heldout_pos"] == [0], task["id"])
                        roles.append(dict(model=family.model, world=seed, split=split, item=task["id"],
                                          target=task["targets"]["X"], generation=gen["gen_text"]))
                if split == "atomic_only":
                    require(counts["n"] == 72, "atomic-only denominator")
                    first.append(dict(model=family.label, seed=seed, arm=arm, **counts))
    require(list(map(len, [roles, decoded, first, fields])) == [4464, 800, 176, 19536], "row counts")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "role_cases.csv.gz", roles)
    write(out / "qwen_L_probe_cases.csv.gz", decoded)
    write(out / "first_by_world.csv", first)
    write(out / "field_pairs.csv.gz", fields)
    write(out / "name_counts.csv", names)
    store(out / "example.json", (json.dumps(case, indent=2) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    extract(args.study, args.fits, args.out)
