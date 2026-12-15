"""Post hoc extraction from saved generations. No training or service calls.

python analysis/extract_inkling.py --study STUDY_ROOT --out NEW_DIRECTORY [--native]

The ordinary path checks the exact marker grammar observed in this archive.
--native additionally cross-checks it with tml-renderers 0.5.0 on Linux.
"""
import argparse
from collections import Counter
import json
from pathlib import Path, PureWindowsPath
import re

import numpy as np

from algenv.programs import classify, parse_program
from algenv.world import World
from batch_a import FAMILIES, INKLING, RESULTS, per_run
from extract_review import lines, name_errors, require, store, word_losses, write

SIZES = dict(atomic=90, iid=300, pair=300, pair_d2=150, atomic_only=180, depth=500, depth_pair=500)
HEADER = [200001, 200004]  # model message, text content
END, STOP, THINKING = 200010, 200006, 200008
LIMIT = 128 + 2 + 2
BOUNDARY = "<|end_message|><|message_model|><|content_text|>"


def text_messages(ids, text):
    """Return the text parts, or None for a reply cut off inside its first message.

    Only accept the structures actually encountered. A new channel (including
    thinking), an extra stop, or a malformed header needs a new review.
    """
    require(ids[:2] == HEADER, "Unexpected message header")
    tags = [i for i in ids if i >= 200000]
    if tags == HEADER and len(ids) == LIMIT:
        require(BOUNDARY not in text, "Incomplete message contains a boundary")
        return None
    parts = text.split(BOUNDARY)
    require(tags == (HEADER + [END]) * len(parts) + [STOP] and ids[-2:] == [END, STOP],
            "Unexpected message structure")
    for i, token in enumerate(ids[:-2]):
        if token == END:
            require(ids[i+1:i+3] == HEADER, "Malformed message boundary")
    return parts


def check_native(renderer, ids, parts):
    from tml_renderers import chat
    from tml_renderers.parse_errors import ParseError

    parser = renderer.render_for_completion([])[1]
    try:
        parsed = list(parser.parse_tokens(ids))
    except ParseError as error:
        require(parts is None and "unterminated_content" in str(error), str(error))
        return
    require(parts is not None and isinstance(parsed[-1].content, chat.ModelEndSampling),
            "Native parser disagrees on the stop")
    require(all(isinstance(m.content, chat.Text) for m in parsed[:-1])
            and [m.content.text for m in parsed[:-1]] == parts, "Native parser disagrees on text")


def foreign_count(text, vocabulary):
    """Reproduce the vocabulary screen in check F, including words touching punctuation."""
    return sum(bool(w) and w not in vocabulary for w in re.split(r"[\s():;.@|]+", text))


def check_messages(folder, tasks, answers, world, arm, seed, renderer):
    vocab = {"x", "return", world.shared_in, world.shared_out, *world.prim_names,
             *world.in_fields, *world.out_fields}
    counts, exceptions = [], []
    for split, size in SIZES.items():
        with np.load(folder / f"{split}.npz", allow_pickle=False) as z:
            ids = z["gen_ids"].tolist()
            offsets = z["gen_offsets"].tolist()
            targets, starts = z["target_ids"], z["item_offsets"]
            require(len(z["gen_was_generated"]) == len(starts) - 1 == size and z["gen_was_generated"].all()
                    and offsets[0] == 0 and offsets[-1] == len(ids)
                    and starts[0] == 0 and starts[-1] == len(targets),
                    f"Generation offsets or source in {folder}")
            require(all(list(targets[i:i + 2]) == HEADER and list(targets[j - 2:j]) == [END, STOP]
                        for i, j in zip(starts[:-1], starts[1:], strict=True)), "Target message markers")
            longest = int(np.diff(starts).max())
        c = Counter(one_word=0, two_words=0, four_words=0, boundary_only=0)
        for task, answer, i, j in zip(tasks[split], answers[split], offsets[:-1], offsets[1:], strict=True):
            seq = ids[i:j]
            require(0 < len(seq) == answer["n_gen_tokens"] <= LIMIT, task["id"])
            parts = text_messages(seq, answer["gen_text"])
            if renderer is not None:
                check_native(renderer, seq, parts)
            c["header"] += seq[:2] == HEADER
            c["thinking"] += THINKING in seq
            c["complete_text"] += parts is not None
            c["multiple"] += bool(parts and len(parts) > 1)
            c["unclosed"] += parts is None
            # F used the flattened string. Check separately whether anything
            # outside the task vocabulary remains after removing message tags.
            if foreign_count(answer["gen_text"], vocab):
                plain = " ".join(parts) if parts else answer["gen_text"]
                n = foreign_count(plain, vocab)
                require(n in (0, 1, 2, 4) and (n or len(parts) > 1), task["id"])
                c[{0: "boundary_only", 1: "one_word", 2: "two_words", 4: "four_words"}[n]] += 1
            if parts is None or len(parts) != 1:
                final = classify(parts[-1], task["prog"], world, arm, "k2") if parts else None
                exceptions.append(dict(seed=seed, arm=arm, split=split, item=task["id"],
                                       target=task["targets"][arm], messages=parts, tokens=len(seq),
                                       original_exact=answer["exact"], original_error=answer["first_error"],
                                       final_exact=final["exact"] if final else None,
                                       final_error=final["first_error"] if final else None))
        require(c["header"] == size, split)
        counts.append(dict(seed=seed, arm=arm, split=split, n=size, max_target=longest,
                           max_generated=max(np.diff(offsets)), **c))
    return counts, exceptions


def substitution(text, arm, expected, junction, trained):
    """Use the requested call slot even if a name is outside the vocabulary."""
    parsed = parse_program(text, arm)
    if not parsed.ok:
        return "unparsed"
    names = [s.prim for s in parsed.steps]
    i = junction + 1
    if names[:i] != expected[:i]:
        return "earlier"
    if len(names) <= i:
        return "stopped"
    if names[i] == expected[i]:
        return "correct"
    if names[i] not in trained:
        return "unknown"
    return "trained" if names[i] in trained[expected[i - 1]] else "other"


def counts(folder, base, tasks, answers, world, family, seed, arm):
    trained = {name: set() for name in world.prim_names}
    for left, right in world.trained("k2"):
        trained[world.prim_names[left]].add(world.prim_names[right])
    outcomes = Counter()
    for task, gen in zip(tasks["pair"], answers["pair"], strict=True):
        expected = [world.prim_names[i] for i in task["prog"]]
        outcomes[substitution(gen["gen_text"], arm, expected, task["heldout_pos"][0], trained)] += 1
    first = [gen for task, gen in zip(tasks["atomic_only"], answers["atomic_only"], strict=True)
             if task["atomic_pos"] == [0]]
    require(len(first) == 72, "Atomic-only first")
    keys = ("trained", "other", "unknown", "correct", "earlier", "stopped", "unparsed")
    return dict(model=family.label, seed=seed, arm=arm, first_exact=sum(x["exact"] for x in first),
                **name_errors(folder, base, arm), **{k: outcomes[k] for k in keys})


def field_observations(folder, tasks, answers, seed, arm):
    refs = word_losses(folder / "atomic.npz", 7 if arm == "L" else 10)
    single = {(t["prog"][0], t["phr"][0]): (t["id"], w)
              for t, w in zip(tasks["atomic"], refs, strict=True)}
    index = 7 if arm == "L" else 13
    for split, key in (("atomic_only", "atomic_pos"), ("pair", "heldout_pos")):
        path = folder / f"{split}.npz"
        losses = word_losses(path, index)
        with np.load(path, allow_pickle=False) as z:
            offsets, words = z["item_offsets"], z["word_index"]
            wrong = z["target_ids"] != z["argmax_ids"]
        for i, (task, answer, (ids, loss)) in enumerate(zip(tasks[split], answers[split], losses, strict=True)):
            if task[key] != [0]:
                continue
            ref, (ref_ids, ref_loss) = single[task["prog"][0], task["phr"][0]]
            require(ids == ref_ids, task["id"])
            begin, end = offsets[i:i + 2]
            word = words[begin:end] == index
            require(word.any(), f"Missing field in {task['id']}")
            greedy_error = wrong[begin:end][word].any()
            first = answer["first_error"] or {}
            if arm == "L":
                first_field = first.get("step") == 0 and first["cls"] == "wrong_own_out_field"
            else:
                first_field = first.get("step") == 1 and first["cls"].startswith("wrong_prev_out_")
            yield dict(seed=seed, arm=arm, split=split, item=task["id"], depth=task["depth"],
                       reference=ref, loss=loss, reference_loss=ref_loss,
                       greedy_error=int(greedy_error), first_field=int(first_field))


def common_config(run, arm, seed):
    """Remove only the two service identifiers and expected per-job attributes."""
    cfg = json.loads((run / "config.json").read_bytes())
    require((cfg.pop("arm"), cfg.pop("seed")) == (arm, seed), "Wrong job identity")
    cfg.pop("attempt_dir")
    cfg.pop("tinker_run_id")
    cfg["tinker_info"].pop("model_id")
    return cfg


def capped_replies(tasks, answers, family, arm, seed):
    """Check the actual decoded length, independent of the number of target tokens."""
    cap = LIMIT if family == INKLING else 128
    for split in ("depth", "depth_pair"):
        for task, gen in zip(tasks[split], answers[split], strict=True):
            if gen["hit_eos"]:
                continue
            require(gen["n_gen_tokens"] == cap, gen["id"])
            yield dict(model=family.label, seed=seed, arm=arm, split=split, item=task["id"],
                       tokens=cap, target_words=len(task["targets"][arm].split()),
                       generated_words=len(gen["gen_text"].split()), first=gen["first_error"]["cls"])


def three_call_roles(tasks, answers, seed):
    """Use exactly the same three-call selection as the original X case table."""
    for split, key in (("atomic_only", "atomic_pos"), ("pair", "heldout_pos")):
        for task, gen in zip(tasks[split], answers[split], strict=True):
            if task["depth"] == 3 and task[key] == [0]:
                require(task["heldout_pos"] == [0], task["id"])
                yield dict(model=INKLING.model, world=seed, split=split, item=task["id"],
                           target=task["targets"]["X"], generation=gen["gen_text"])


def extract(study, out, renderer=None):
    require(not out.exists(), "Choose a new output directory")
    counts_by_world, fields, messages, exceptions, depth = [], [], [], [], []
    configs, capped, roles = [], [], []
    for family in (INKLING, *FAMILIES[:3]):
        grid = per_run(family, RESULTS / family.main / "summary.json")
        for seed in range(8):
            base = study / "data/exp1" / f"seed{seed}"
            world = World.from_json((base / "world.json").read_text(encoding="utf8"))
            splits = SIZES if family == INKLING else ("pair", "atomic_only", "depth", "depth_pair")
            tasks = {s: lines(base / "k2" / f"test_{s}.jsonl") for s in splits}
            for arm in "ULXP":
                row = grid[arm, seed]
                run = study / PureWindowsPath(row["attempt"]).as_posix()
                root = study / "runs/exp1/main" / family.model / "k2" / arm / f"seed{seed}"
                require(run.resolve().parent == root.resolve(), "Unexpected attempt path")
                step = json.loads((run / "done.json").read_bytes())["steps"]
                folder = run / "eval" / f"step_{step:06d}"
                answers = {s: lines(folder / f"{s}.jsonl") for s in splits}
                for split in splits:
                    pairs = zip(tasks[split], answers[split], strict=True)
                    require(len(answers[split]) == SIZES[split] and all(
                        t["id"] == x["id"] and x["gen_source"] == "generated"
                        and x["exact"] == (t["targets"][arm].split() == x["gen_text"].split())
                        for t, x in pairs), f"Task join failed for {run} {split}")
                    require(sum(x["exact"] for x in answers[split]) == round(row[f"{split}.exact"] * SIZES[split]),
                            f"Run score differs for {run} {split}")
                counts_by_world.append(counts(folder, base, tasks, answers, world, family, seed, arm))
                limited = list(capped_replies(tasks, answers, family, arm, seed))
                require(len(limited) == row["n_not_eos"], "Unexpected missing stop outside depth splits")
                capped.extend(limited)
                if family != INKLING:
                    continue
                require(step == 800, "Wrong Inkling checkpoint")
                configs.append(common_config(run, arm, seed))
                if arm in "LX":
                    fields.extend(field_observations(folder, tasks, answers, seed, arm))
                if arm == "X":
                    roles.extend(three_call_roles(tasks, answers, seed))
                    # Include every success and every failure at this length.
                    for task, answer in zip(tasks["depth"], answers["depth"], strict=True):
                        if task["depth"] == 8:
                            require(task["heldout_pos"] == [], "Unexpected novel junction")
                            first = answer["first_error"] or {}
                            depth.append(dict(seed=seed, item=task["id"], target=task["targets"]["X"],
                                              generation=answer["gen_text"], first=first.get("cls", "exact"),
                                              step=first.get("step")))
                cells, cases = check_messages(folder, tasks, answers, world, arm, seed, renderer)
                messages.extend(cells)
                exceptions.extend(cases)
    require(len(configs) == 32 and all(c == configs[0] for c in configs), "Inkling settings differ")
    require((len(counts_by_world), len(messages), len(fields)) == (128, 224, 3552), "Unexpected coverage")
    require(len(depth) == 800, "Incomplete eight-call X set")
    require(len(roles) == 1488, "Incomplete three-call X set")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "by_world.csv", counts_by_world)
    write(out / "fields.csv.gz", fields)
    write(out / "depth8_X.csv.gz", depth)
    write(out / "role_cases.csv.gz", roles)
    write(out / "limits.csv.gz", capped)
    write(out / "messages.csv", messages)
    store(out / "exceptions.json", (json.dumps(exceptions, indent=2) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--native", action="store_true", help="Also parse each Inkling reply with tml-renderers")
    args = p.parse_args()
    native = None
    if args.native:
        from tml_renderers.renderers import Inkling2
        native = Inkling2(0.0)
        require(list(native.stop()) == [STOP], "Unexpected renderer stop token")
    extract(args.study, args.out, native)
    print("Extracted four families and checked 64,640 Inkling replies" +
          (" with the native renderer." if native is not None else " from the stored token IDs."))
