"""Check historical file identities. Optionally export copies to a new directory.

Never imports an archived trainer or treats this check as a launch gate.
"""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "provenance"
INKLING_GATE = "main_inkling_20261211-211839"
GATES = (
    "main_pretrained_20261210-104057", "main_qwen_gc_20261210-182315",
    "main_rp_gemma_20261211-080616", "main_rp_gemma_20261211-080741",
    "main_rp_scratch_20261211-112824",
    "main_rp_smollm3_20261211-080618", "main_rp_smollm3_20261211-080743",
    INKLING_GATE,
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def location(base, name):
    path = (base / name).resolve()
    check(path.is_relative_to(base.resolve()), f"Path outside {base}: {name}")
    return path


def digest(data):
    return sha256(data).hexdigest()


def emit(out, name, data):
    if out is None:
        return
    path = location(out, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("xb") as f:
        f.write(data)
    os.replace(temp, path)


def restored_bytes(out):
    restored = {}
    with (DOCS / "line_endings.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["path"]
            published = location(ROOT, name).read_bytes()
            check(digest(published) == row["published_sha256"], f"Published digest for {name}")
            indices = row["crlf_lines"]
            if indices == "all":
                local = published.replace(b"\n", b"\r\n")
            else:
                selected = {int(i) for i in indices.split()}
                local = b"".join(line.replace(b"\n", b"\r\n") if i in selected else line
                                 for i, line in enumerate(published.splitlines(True), 1))
            check(digest(local) == row["worktree_sha256"], f"Restored digest for {name}")
            restored[name] = local
            emit(out, f"worktree/{name}", local)
    check(len(restored) == 107, "Incomplete newline inventory")
    return restored


def check_freezes(restored, out):
    notes = (ROOT / "docs/STAGE0.md").read_text(encoding="utf8")
    predictions = restored["analysis/PREDICTIONS_from_qwen.md"]
    check(digest(predictions) in notes, "Prediction record")
    for name in ("INKLING_QUESTIONS.md", "INKLING_OUTCOMES.md", "inkling_compare.py"):
        check(digest((ROOT / "analysis" / name).read_bytes()) in notes, f"Notebook digest for {name}")
    # The post hoc script is a dated record, separate from the frozen comparison.
    check(digest((ROOT / "analysis/inkling_posthoc.py").read_bytes()) in notes,
          "Notebook digest for Inkling post hoc revision c")
    # Only prefixes were recorded for these four scripts at the later freeze.
    for name in ("explore_probes.py", "explore_cuts.py", "score_predictions.py", "decision_rule.py"):
        key = f"analysis/{name}"
        data = restored[key] if key in restored else location(ROOT, key).read_bytes()
        check(f"`{name}` `{digest(data)[:8]}..." in notes, f"Notebook prefix for {name}")

    changes = json.loads((DOCS / "qwen_edits.json").read_bytes())
    scripts = re.findall(r"`analysis/(\w+\.py)` ([0-9a-f]{64})", predictions.decode("utf8"))
    check(len(scripts) == 5, "Expected five Qwen script hashes")
    for name, expected in scripts:
        data = (ROOT / "analysis" / name).read_bytes()
        if name in changes:
            spec = changes[name]
            check(digest(data) == spec["published_sha256"], f"Edit base for {name}")
            lines = data.decode("utf8").splitlines(True)
            for edit in reversed(spec["reverse_edits"]):
                lines[edit["start"]:edit["stop"]] = edit["lines"]
            data = "".join(lines).encode()
            if spec["crlf"]:
                data = data.replace(b"\n", b"\r\n")
        check(digest(data) == expected, f"Original script {name}")
        emit(out, f"qwen/analysis/{name}", data)
    print("Verified five Qwen scripts, the predictions, four later prefixes and three Inkling records.")


def check_gates(restored, out):
    helper = "scripts/jobs_common.py"
    original = (DOCS / "jobs_common.batch-a.py.txt").read_bytes()
    emit(out, f"batch-a/{helper}", original)

    def check_sources(record, historical):
        for key, expected in record.items():
            data = historical[key] if key in historical else location(ROOT, key).read_bytes()
            check(digest(data) == expected, f"Historical source {key}")

    batch_a = {**restored, helper: original}
    check_sources(json.loads((ROOT / "configs/env/local_source_sha256.json").read_bytes()), batch_a)
    passed = 0
    for name in GATES:
        entry = json.loads((ROOT / "gate/records" / f"{name}.json").read_bytes())
        # Inkling launched after the queue helper changed. Use the released helper for it.
        check_sources(entry["source_sha256"], restored if name == INKLING_GATE else batch_a)
        jobs = json.loads(location(ROOT, entry["jobs_file"]).read_bytes())
        check(digest(json.dumps(jobs, sort_keys=True).encode()) == entry["jobs_sha256"], name)
        if name == INKLING_GATE:
            check(entry["passed"] and len(jobs) == entry["n_jobs"] == 32, "Inkling job list")
            check(len(entry["results"]) == entry["n_signatures"] == 4
                  and all(not sig["problems"] for sig in entry["results"]), "Inkling gate")
        passed += int(entry["passed"])
    check(passed == 6, "Unexpected gate status")
    print(f"Checked {len(restored)} newline restorations, the source manifest and {len(GATES)} historical "
          f"main gates ({passed} passed, {len(GATES) - passed} failed).")


def portable(data, lines):
    """Convert only non-standard NaN values, including undefined fit statistics."""
    missing = 0

    def replace(value):
        nonlocal missing
        check(value == "NaN", f"Unexpected nonfinite value {value}")
        missing += 1
        return None

    def encode(blob):
        obj = json.loads(blob, parse_constant=replace)
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=None if lines else 2)

    parts = data.splitlines() if lines else [data]
    return ("\n".join(encode(part) for part in parts) + "\n").encode(), missing


def verify(out=None):
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    restored = restored_bytes(out)
    check_freezes(restored, out)
    check_gates(restored, out)
    manifest = (DOCS / "results.sha256").read_text(encoding="utf8").splitlines()
    files = missing = 0
    for row in manifest:
        expected, name = row.split("  ", 1)
        raw = location(ROOT, name).read_bytes()
        check(digest(raw) == expected, f"Result digest for {name}")
        data, count = portable(raw, name.endswith(".jsonl"))
        files += int(count > 0)
        missing += count
        emit(out, f"portable/{name}", data)
    check((len(manifest), files, missing) == (50, 14, 547), "Unexpected release inventory")
    print(f"Validated {len(manifest)} JSON/JSONL files. Portable copies use null for "
          f"{missing} undefined values in {files} files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New export directory. Omit for a read-only check.")
    verify(parser.parse_args().out)
