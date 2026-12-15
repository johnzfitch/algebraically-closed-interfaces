"""Select one release or explicitly named replacement per Batch A family.

Used by both the decision replay and the figure builder. No glob on results.
"""
from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


@dataclass(frozen=True)
class Family:
    label: str
    model: str
    main: str
    explore: str
    worlds: int = 8


# The historical selector takes only the initial four releases. The later
# Inkling result has a service metadata warning checked separately.
INKLING = Family("Inkling", "inkling-2-mini", "main_inkling_20261214-160927", "inkling_main_20261215")
FAMILIES = (
    Family("Qwen", "qwen3.5-2b-base", "main_qwen_gc_20261211-031733", "explore_qwen_20261211"),
    Family("Gemma", "gemma-4-e2b", "main_rp_gemma_20261211-181122", "explore_gemma_20261212"),
    Family("SmolLM3", "smollm3-3b-base", "main_rp_smollm3_20261211-181132", "explore_smollm3_20261212"),
    Family("Scratch", "scratch", "main_rp_scratch_20261211-181212", "explore_scratch_20261212", 20),
)


def select(replacements=()):
    """Require an explicit choice when a family has several attempts."""
    by_id = {family.model: family for family in FAMILIES}
    changes = {}
    for path in replacements:
        path = Path(path).resolve()
        if path.name != "summary.json":
            raise ValueError(f"Expected an analysis directory's summary.json, got {path}")
        model = json.loads(path.read_bytes())["model"]
        if model not in by_id or model in changes:
            raise ValueError(f"Unknown or repeated Batch A model {model}")
        changes[model] = path

    paths = {}
    for family in FAMILIES:
        path = changes.get(family.model, RESULTS / family.main / "summary.json")
        data = json.loads(path.read_bytes())
        if (data["model"] != family.model or data["coverage"] != "k2"
                or data["seeds"] != list(range(family.worlds))
                or data["n_runs"] != 4 * family.worlds or data["problems"]):
            raise ValueError(f"Incomplete or incompatible summary at {path}")
        paths[family] = path
    return paths


def per_run(family, summary):
    rows = [json.loads(line) for line in summary.with_name("per_run.jsonl").read_bytes().splitlines()]
    expected = {(a, s) for a in "ULXP" for s in range(family.worlds)}
    keys = {(r["arm"], r["seed"]) for r in rows}
    if (keys != expected or len(rows) != len(keys)
            or any(r["model"] != family.model for r in rows)):
        raise ValueError(f"Wrong model or incomplete arm-by-world grid near {summary}")
    grid = {(r["arm"], r["seed"]): r for r in rows}
    published = json.loads(summary.read_bytes())["contrasts"]["exact"]["gap_pp"]
    for arm, seed in sorted(keys):
        row = grid[arm, seed]
        actual = 100 * (row["iid.exact"] - row["pair.exact"])
        if not math.isclose(actual, published[arm]["per_seed"][seed], abs_tol=.00051):
            raise ValueError(f"Per-run and summary gaps disagree for {family.label} {arm} {seed}")
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for decision.json")
    parser.add_argument("--summary", type=Path, action="append", default=[],
                        help="Replace one family's archived summary. Repeat for distinct models.")
    args = parser.parse_args()
    paths = select(args.summary)
    for family, summary in paths.items():
        per_run(family, summary)
    args.out.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, HERE / "decision_rule.py", args.out / "decision.json",
                    *paths.values()], check=True)


if __name__ == "__main__":
    main()
