"""Offline regression checks. All output locations are fresh pytest fixture directories."""
import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest

import batch_a
import verify_archive
from verify import flip_p
from verify_archive import portable

ROOT = Path(__file__).resolve().parents[1]


def test_offline_check_has_no_site_dependencies(tmp_path):
    result = subprocess.run([sys.executable, "-B", "-S", ROOT / "analysis/verify.py"],
                            cwd=tmp_path, check=True, capture_output=True, text=True)
    assert "Batch A and Inkling verified (208 runs). PLAN verdict: inconclusive." in result.stdout
    assert "Q1 below the comparison mean in 4 of 8" in result.stdout
    assert "Q2 positive within Inkling in 8 of 8" in result.stdout
    assert "Inkling messages: 64,639 complete" in result.stdout
    assert "Sign-count difference" in result.stdout
    assert not list(tmp_path.iterdir())


def test_explicit_selection_keeps_the_other_three_models(tmp_path):
    archived = batch_a.select()
    qwen = batch_a.FAMILIES[0]
    alternate = tmp_path / "summary.json"
    alternate.write_bytes(archived[qwen].read_bytes())
    selected = batch_a.select([alternate])
    assert selected == {**archived, qwen: alternate.resolve()}
    with pytest.raises(ValueError, match="repeated"):
        batch_a.select([archived[qwen], alternate])


def test_inkling_archive_includes_the_job_list_and_the_later_queue_helper(tmp_path):
    out = tmp_path / "export"
    verify_archive.verify(out)
    gate = json.loads((out / "worktree/gate/records/main_inkling_20261211-211839.json").read_bytes())
    jobs = json.loads((out / "worktree" / gate["jobs_file"]).read_bytes())
    assert [(j["args"]["seed"], j["args"]["arm"]) for j in jobs] == [
        (seed, arm) for seed in range(8) for arm in "ULXP"]
    assert all(j["trainer"] == "tinker_pipe" and j["args"]["n-composed"] == 2000 for j in jobs)
    helper = "scripts/jobs_common.py"
    assert gate["source_sha256"][helper] != verify_archive.digest((out / "batch-a" / helper).read_bytes())
    for path in ("inkling_main_20261215/inkling_compare.json", "inkling_posthoc_20261215c/posthoc.json"):
        assert json.loads((out / "portable/analysis/results" / path).read_bytes()) == json.loads(
            (batch_a.RESULTS / path).read_bytes())


@pytest.mark.parametrize("change", [dict(model="unknown"), dict(coverage="dense"), dict(n_runs=31),
                                   dict(problems=["incomplete"]), dict(seeds=[0, 1, 2])])
def test_invalid_replacement_raises(tmp_path, change):
    data = json.loads(next(iter(batch_a.select().values())).read_bytes())
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({**data, **change}), encoding="utf8")
    with pytest.raises(ValueError):
        batch_a.select([path])


@pytest.mark.parametrize("defect", ["duplicate", "missing", "mismatch"])
def test_per_run_table_must_match_its_summary(tmp_path, defect):
    family, original = next(iter(batch_a.select().items()))
    summary = tmp_path / "summary.json"
    summary.write_bytes(original.read_bytes())
    rows = original.with_name("per_run.jsonl").read_bytes().splitlines()
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "missing":
        rows.pop()
    else:
        rows[0] = json.dumps({**json.loads(rows[0]), "iid.exact": .25}).encode()
    (tmp_path / "per_run.jsonl").write_bytes(b"\n".join(rows))
    with pytest.raises(ValueError):
        batch_a.per_run(family, summary)


def test_fresh_decision_replays_and_will_not_overwrite(tmp_path):
    out = tmp_path / "replay"
    script = ROOT / "analysis/batch_a.py"
    cmd = [sys.executable, "-B", "-S", script, "--out", out]
    subprocess.run(cmd, check=True, capture_output=True)
    raw = (out / "decision.json").read_bytes()
    replay = json.loads(raw)
    expected = json.loads((batch_a.RESULTS / "decision_20261212/decision.json").read_bytes())
    for record in (replay, expected):
        for model in record["models"].values():
            model.pop("summary")
    assert replay == expected
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert (out / "decision.json").read_bytes() == raw


def test_exact_sign_flip_includes_zeroes_and_equal_tails():
    counts = [1, 2, -3, 0, 5, 0]
    all_sums = [sum(s * x for s, x in zip(signs, counts))
                for signs in itertools.product((-1, 1), repeat=len(counts))]
    assert flip_p(counts) == sum(abs(v) >= abs(sum(counts)) for v in all_sums) / len(all_sums)
    assert flip_p([0] * 8) == 1


def test_portable_export_preserves_strings_and_zeroes():
    raw = b'{"empty": NaN, "text": "NaN"}\n{"zero": 0}\n'
    strict, missing = portable(raw, lines=True)
    assert missing == 1
    assert list(map(json.loads, strict.splitlines())) == [{"empty": None, "text": "NaN"}, {"zero": 0}]
    with pytest.raises(ValueError):
        portable(b'{"bad": Infinity}', lines=False)
