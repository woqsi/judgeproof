# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Item 6: `labels-needed` and `position-bias` read the settings file (woqsi/ops#8 contract 2.3; cut first if
the week runs short, then this file moves to 0.3.1).

`[labels_needed]` keys mirror the flags (pilot, kappa, minority, judge_minority, width, n, sims, reps, seed);
`[position_bias]` keys: id_col, ab_col, ba_col, a_label, b_label, reps, seed, max_flip_rate. `labels-needed
--pilot` also reads `[labels]`. Precedence flag > file > default; a typo exits 2 for the command that reads
the table and no other.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from .qa.agree import pf_pairs, single, write_config, write_csv
from .qa.cli import judgeproof

ROOT = pathlib.Path(__file__).resolve().parents[1]
SWAPS = ROOT / "tests/corpus/agreement/data/swaps.csv"
LN_FAST = ["--sims", "40", "--reps", "300", "--n", "50", "--n", "200"]


def _run(tmp_path, *argv):
    out = tmp_path / f"o{len(list(tmp_path.glob('o*.json')))}.json"
    r = judgeproof(*argv, "--json", out, cwd=tmp_path)
    return r, (json.loads(out.read_text()) if out.is_file() else None)


# ---------------------------------------------------------------- position-bias

def test_criterion5_max_flip_rate_from_the_file(tmp_path):
    write_config(tmp_path, {"position_bias": {"max_flip_rate": 0.1}})
    r, _ = _run(tmp_path, "position-bias", SWAPS)
    assert r.code == 1, r.explain()
    r, _ = _run(tmp_path, "position-bias", SWAPS, "--max-flip-rate", "0.5")
    assert r.code == 0, "the flag wins over the file\n" + r.explain()


@pytest.mark.parametrize("key,value", [("reps", 500), ("seed", 3)])
def test_position_bias_settings_change_the_result(tmp_path, key, value):
    _, plain = _run(tmp_path, "position-bias", SWAPS)
    write_config(tmp_path, {"position_bias": {key: value}})
    _, changed = _run(tmp_path, "position-bias", SWAPS)
    assert plain["flip_rate"]["ci95"] != changed["flip_rate"]["ci95"]


def test_position_bias_column_and_label_settings(tmp_path):
    rows = [r.split(",") for r in SWAPS.read_text().splitlines()[1:]]
    swap = {"A": "left", "B": "right", "tie": "tie"}
    path = write_csv(tmp_path / "s.csv", ["key", "first", "second"], [[i, swap[a], swap[b]] for i, a, b in rows])
    write_config(tmp_path, {"position_bias": {"id_col": "key", "ab_col": "first", "ba_col": "second",
                                              "a_label": "left", "b_label": "right"}})
    r, got = _run(tmp_path, "position-bias", path)
    assert r.code == 0, r.explain()
    (tmp_path / "plain").mkdir()
    _, want = _run(tmp_path / "plain", "position-bias", SWAPS)
    assert got["flip_rate"] == want["flip_rate"]


def test_position_bias_typo_is_exit2_and_names_the_key(tmp_path):
    write_config(tmp_path, {"position_bias": {"max_flip_rat": 0.1}})
    r, _ = _run(tmp_path, "position-bias", SWAPS)
    assert r.code == 2 and "max_flip_rate" in r.stderr, r.explain()


# ---------------------------------------------------------------- labels-needed

def test_labels_needed_reads_its_table(tmp_path):
    write_config(tmp_path, {"labels_needed": {"kappa": 0.6, "minority": 0.3, "sims": 40, "reps": 300,
                                              "n": [50, 200]}})
    r, got = _run(tmp_path, "labels-needed")
    assert r.code == 0, r.explain()
    assert [g["n"] for g in got["grid"]] == [50, 200]


@pytest.mark.parametrize("key,value", [("width", 0.3), ("sims", 60), ("reps", 500), ("seed", 4),
                                       ("judge_minority", 0.1)])
def test_labels_needed_settings_change_the_result(tmp_path, key, value):
    # A flag beats the file, so the fast flags must leave out the setting under test (Eng, round 1).
    fast = [a for n, a in enumerate(LN_FAST) if f"--{key}" not in (a, LN_FAST[n - 1] if n else "")]
    _, plain = _run(tmp_path, "labels-needed", "--kappa", "0.6", "--minority", "0.3", *fast)
    write_config(tmp_path, {"labels_needed": {key: value}})
    _, changed = _run(tmp_path, "labels-needed", "--kappa", "0.6", "--minority", "0.3", *fast)
    assert plain != changed, f"{key} = {value} changed nothing"


def test_labels_needed_flag_beats_file(tmp_path):
    write_config(tmp_path, {"labels_needed": {"width": 0.3}})
    _, flag = _run(tmp_path, "labels-needed", "--kappa", "0.6", "--minority", "0.3", "--width", "0.2", *LN_FAST)
    (tmp_path / "judgeproof.toml").unlink()
    _, plain = _run(tmp_path, "labels-needed", "--kappa", "0.6", "--minority", "0.3", "--width", "0.2", *LN_FAST)
    assert flag == plain


def test_labels_needed_typo_is_exit2(tmp_path):
    write_config(tmp_path, {"labels_needed": {"sim": 40}})
    r, _ = _run(tmp_path, "labels-needed", "--kappa", "0.6", "--minority", "0.3")
    assert r.code == 2 and "sims" in r.stderr, r.explain()


def test_labels_needed_pilot_reads_the_labels_table(tmp_path):
    pairs = pf_pairs(300, seed=1)
    plain = single(tmp_path / "plain.csv", pairs)
    renamed = write_csv(tmp_path / "renamed.csv", ["item", "gold", "model"],
                        [[f"t{n:05d}", h, j] for n, (h, j) in enumerate(pairs)])
    _, want = _run(tmp_path, "labels-needed", "--pilot", plain, *LN_FAST)
    write_config(tmp_path, {"labels": {"id_col": "item", "human_cols": ["gold"], "judge_col": "model"}})
    r, got = _run(tmp_path, "labels-needed", "--pilot", renamed, *LN_FAST)
    assert r.code == 0, r.explain()
    assert got["grid"] == want["grid"]


def test_labels_needed_pilot_ignore_case(tmp_path):
    pairs = [("pass", "Pass"), ("fail", "FAIL")] * 100 + [("pass", "fail")] * 20
    p = single(tmp_path / "p.csv", pairs)
    r, got = _run(tmp_path, "labels-needed", "--pilot", p, "--ignore-case", *LN_FAST)
    assert r.code == 0 and "kappa 0.8" in got["source"], r.explain()


def test_labels_needed_settings_do_not_affect_agreement(tmp_path):
    write_config(tmp_path, {"labels_needed": {"width": 0.3}, "position_bias": {"reps": 500}})
    r = judgeproof("agreement", ROOT / "tests/fixtures/mtbench_binary.csv", cwd=tmp_path)
    assert r.code == 0, r.explain()
