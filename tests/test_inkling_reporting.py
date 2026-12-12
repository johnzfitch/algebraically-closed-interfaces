"""Synthetic checks of the recorded scoring rules. No model, network or run directory."""
import json

import numpy as np
import pytest

from algenv.evaluate import score_and_write
from algenv.world import make_world

pytest.importorskip("scipy", reason="The frozen Inkling script imports SciPy")
import inkling_compare as comparison


def test_opening_tokens_cannot_classify_a_whole_conversation(tmp_path, monkeypatch):
    # Toy token IDs. 10,11 open the program message. 20,21 open a different message.
    # Case 1 includes a second message after the trained header. Case 2 ends in
    # a correct program but also contains earlier text. Case 3 lacks a header.
    world = make_world("synthetic", 0, [f"word{i}" for i in range(400)], "synthetic")
    tokens = {10: "<start>", 11: "<program>", 12: world.prim_names[0],
              20: "<start>", 21: "<other>", 22: "extra"}
    sequences = [[10, 11, 12, 99], [10, 11, 12, 20, 21, 22, 99],
                 [20, 21, 22, 10, 11, 12, 99], [12, 99], [10, 99]]
    tasks = [dict(id=str(i), depth=1, prog=[0], heldout_pos=[], atomic_pos=[])
             for i in range(len(sequences))]
    tf = [dict(target_ids=np.array(sequences[0]), target_logprob=np.zeros(4)) for _ in tasks]
    score_and_write(tasks, "toy", world, "P", "k2", tmp_path, tf, np.array([True] + [False] * 4),
                    sequences, np.ones(len(tasks), dtype=bool), 99,
                    lambda ids: " ".join(tokens[x] for x in ids), strip_prefix=[10, 11])
    with np.load(tmp_path / "toy.npz") as data:
        monkeypatch.setattr(comparison, "load", lambda *_: data)
        assert comparison.header_keep("synthetic", "toy") == ({0, 1}, 5)
        assert data["gen_ids"].tolist() == [x for row in sequences for x in row]
    scored = [json.loads(s) for s in (tmp_path / "toy.jsonl").read_bytes().splitlines()]
    assert [r["exact"] for r in scored] == [True, False, False, True, False]
    assert "<other>" in scored[2]["gen_text"]


def test_stopped_early_means_fewer_parsed_calls(monkeypatch):
    rows = [
        {"depth": 5, "exact": True},
        {"depth": 5, "exact": False, "first_error": {"cls": "wrong_length", "detail": "3 steps, want 5"}},
        {"depth": 5, "exact": False, "first_error": {"cls": "wrong_length", "detail": "6 steps, want 5"}},
        {"depth": 5, "exact": False, "first_error": {"cls": "unparseable"}},
        {"depth": 5, "exact": False, "first_error": {"cls": "wrong_order"}},
    ]
    monkeypatch.setattr(comparison, "attempt", lambda *_: "synthetic")
    monkeypatch.setattr(comparison, "final_dir", lambda *_: "synthetic")
    monkeypatch.setattr(comparison, "lines", lambda *_: rows)
    assert comparison.depth_table("toy", "toy", 0, "X")[5] == {
        "n": 5, "exact": 1, "stopped_early": 1, "ran_long": 1, "unparseable": 1, "wrong_primitive": 1,
    }
    assert comparison.depth_table("toy", "toy", 0, "X", keep={0, 1})[5] == {
        "n": 2, "exact": 1, "stopped_early": 1,
    }
