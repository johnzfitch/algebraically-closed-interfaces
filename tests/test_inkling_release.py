"""Regression checks for the four-family decision and the later reply audit."""
import json

import pytest

from batch_a import INKLING, RESULTS
from extract_inkling import (BOUNDARY, END, HEADER, LIMIT, STOP, THINKING, common_config,
                             extract, foreign_count, substitution, text_messages)
from verify import verdict
from verify_inkling import reference


def test_decision_requires_three_gated_families_and_unanimity_for_null():
    positive, null, neither = (True, False), (False, True), (False, False)
    assert verdict([null, null]) == "inconclusive"
    assert verdict([null] * 3) == "null"
    assert verdict([null] * 3 + [neither]) == "inconclusive"
    assert verdict([positive] * 2 + [null] * 2) == "inconclusive"
    assert verdict([positive] * 3 + [null]) == "substantial support"


def test_integrity_exception_is_specific(tmp_path):
    summary = json.loads((RESULTS / INKLING.main / "summary.json").read_bytes())
    assert reference(summary)["gate_every_seed"]
    summary["config_keys_that_vary"]["learning_rate"] = 1
    with pytest.raises(ValueError, match="integrity warning"):
        reference(summary)
    configs = []
    for seed in range(2):
        folder = tmp_path / str(seed)
        folder.mkdir()
        cfg = dict(arm="P", seed=seed, attempt_dir=str(folder), tinker_run_id=str(seed),
                   tinker_info=dict(model_id=str(seed), revision="fixed"), learning_rate=.01)
        (folder / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        configs.append(common_config(folder, "P", seed))
        with pytest.raises(ValueError, match="job identity"):
            common_config(folder, "U", seed)
    assert configs[0] == configs[1] == dict(tinker_info=dict(revision="fixed"), learning_rate=.01)


def test_no_overwrite(tmp_path):
    with pytest.raises(ValueError, match="new output directory"):
        extract(tmp_path, tmp_path)


def test_vocabulary_screen_separates_punctuation_and_markers():
    vocab = {"first", "second"}
    assert foreign_count("first |This second", vocab) == 1
    assert foreign_count("first;The End", vocab) == 2
    assert foreign_count("first" + BOUNDARY + "second", vocab) > 0
    assert foreign_count("first second", vocab) == 0


def test_reply_boundaries_and_incomplete_text():
    assert text_messages(HEADER + [42, END, STOP], "first") == ["first"]
    ids = HEADER + [42, END] + HEADER + [70, END, STOP]
    assert text_messages(ids, "first" + BOUNDARY + "second") == ["first", "second"]
    assert text_messages(HEADER + [42] * (LIMIT - 2), "cut") is None
    for seq in [ids, HEADER + [THINKING, END, STOP], HEADER + [42], [42, END, STOP],
                HEADER + [42, END, STOP, STOP]]:
        with pytest.raises(ValueError, match="message"):
            text_messages(seq, "first")


@pytest.mark.parametrize("program, slot, expected", [
    ("a | unknown | d", 0, "unknown"),  # dropping the unknown would move d into its slot
    ("a | d | c", 0, "trained"),
    ("a | c | d", 0, "other"),
    ("a | b | d", 0, "correct"),
    ("a | b | d", 1, "trained"),
    ("a | unknown | d", 1, "earlier"),
    ("a | b", 1, "stopped"),
    ("a || d", 0, "unparsed"),
])
def test_successor_condition_uses_the_generated_slot(program, slot, expected):
    trained = {"a": {"d"}, "b": {"d"}, "c": set(), "d": set()}
    assert substitution(program, "P", ["a", "b", "c"], slot, trained) == expected
