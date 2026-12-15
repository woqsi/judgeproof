# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""`judgeproof agreement` 0.3.0: flags, the settings file, gates and exit codes.

Contract: woqsi/ops#8 (Product's proposal as amended by the reply; section 6 of the reply wins).
Acceptance criteria 1 (1-5 scores), 5 (settings file), 6 (other gates and options); the exit-code
table (2.5); the reps rule; "every setting changes the result" (plan 4.7).
Tests assert on exit codes and `gate.checks` (kind, label, basis, threshold, value, passed,
confidence), not on `detail` wording.
"""
from __future__ import annotations

import json

import pytest

from .conftest import FIXTURES
from .qa.agree import (
    AGREEMENT_KEYS,
    CHECK_KINDS,
    LABELS_KEYS,
    agree,
    long,
    ordinal_pairs,
    panel_items,
    pf_pairs,
    single,
    wide,
    wide_flags,
    write_config,
    write_csv,
)

SW = FIXTURES / "mtbench_stronger_weaker.csv"


def _fail_printed(run):
    """Exit 1 only ever means a printed [FAIL] (reply: top-level handler)."""
    assert run.code == 1, run.explain()
    assert "[FAIL]" in run.out.stdout, f"exit 1 without a printed [FAIL]\n{run.explain()}"


def _exit2(run):
    assert run.out.crash is None, run.explain()
    assert run.code == 2, f"expected exit 2 (bad input)\n{run.explain()}"


def _check(run, kind, label=None):
    cs = run.checks(kind, label)
    assert len(cs) == 1, f"expected one `{kind}` check{f' on {label!r}' if label else ''}, got {cs}\n{run.explain()}"
    return cs[0]


# ---------------------------------------------------------------- criterion 1: 1-5 scores

def _scores(n, good, seed):
    """1-5 scores. A good judge is right 95% of the time and off by one otherwise; a bad one is unrelated
    to the human (its quadratic weighted kappa is near 0)."""
    import random

    if good:
        return ordinal_pairs(n, acc=0.95, seed=seed)
    rnd = random.Random(seed)
    return [(str(rnd.randint(1, 5)), str(rnd.randint(1, 5))) for _ in range(n)]


@pytest.mark.parametrize("good,expect", [(True, 0), (False, 1)])
def test_criterion1_weighted_kappa_gate(tmp_path, good, expect):
    path = single(tmp_path / "scores.csv", _scores(400, good, seed=1))
    run = agree(path, "--weights", "quadratic", "--label-order", "1,2,3,4,5", "--min-weighted-kappa", "0.7",
                workdir=tmp_path)
    assert run.report, run.explain()
    a = run.report["all"]
    assert a["kappa"]["value"] is not None and len(a["kappa"]["ci"]) == 2, "unweighted kappa is still reported"
    kw = a["kappa_weighted"]
    assert kw["weights"] == "quadratic" and len(kw["ci"]) == 2 and len(kw["ci95"]) == 2
    c = _check(run, "min_weighted_kappa")
    assert c["threshold"] == 0.7 and c["basis"] == "lower" and c["confidence"] == 0.95
    assert c["value"] == kw["ci"][0], "the weighted kappa gate reads the lower bound"
    assert c["passed"] is (kw["ci"][0] >= 0.7)
    if expect:
        _fail_printed(run)
        assert any("0.7" in f for f in run.report["gate"]["failures"]), "the failure names the threshold"
    else:
        assert run.code == 0, run.explain()
    assert "weighted" in run.out.stdout.lower(), "the terminal shows the weighted kappa"


def test_min_weighted_kappa_without_weights_is_exit2(tmp_path):
    path = single(tmp_path / "s.csv", ordinal_pairs(200, seed=2))
    _exit2(agree(path, "--min-weighted-kappa", "0.5", workdir=tmp_path))


def test_weights_with_non_numeric_labels_and_no_order_is_exit2(tmp_path):
    path = single(tmp_path / "s.csv", pf_pairs(200))
    _exit2(agree(path, "--weights", "linear", workdir=tmp_path))


@pytest.mark.parametrize("order", ["1,2,3,4", "1,2,3,3,4,5", "5"])
def test_bad_label_order_is_exit2(tmp_path, order):
    """A data label not in the order; a duplicate; a single entry (reply 2.5)."""
    path = single(tmp_path / "s.csv", ordinal_pairs(200, seed=3))
    _exit2(agree(path, "--weights", "linear", "--label-order", order, workdir=tmp_path))


def test_judge_label_outside_order_names_the_judge_column(tmp_path):
    pairs = ordinal_pairs(200, seed=4)
    pairs[7] = (pairs[7][0], "ERROR")
    path = single(tmp_path / "s.csv", pairs)
    run = agree(path, "--weights", "linear", "--label-order", "1,2,3,4,5", workdir=tmp_path)
    _exit2(run)
    assert "judge" in run.out.stderr.lower() and "ERROR" in run.out.stderr


def test_weighted_kappa_with_one_position_in_use_is_null_and_gate_fails(tmp_path):
    path = single(tmp_path / "s.csv", [("3", "3")] * 120)
    run = agree(path, "--weights", "quadratic", "--label-order", "1,2,3,4,5", "--min-weighted-kappa", "0.1",
                workdir=tmp_path)
    assert run.report, run.explain()
    assert run.report["all"]["kappa_weighted"]["value"] is None
    _fail_printed(run)


# ---------------------------------------------------------------- criterion 5: settings file

@pytest.mark.parametrize("name", ["judgeproof.toml", "pyproject.toml"])
def test_criterion5_gates_from_the_settings_file(tmp_path, name):
    write_config(tmp_path, {"agreement": {"min_kappa": 0.6, "min_recall": {"weaker": 0.8}}}, name=name)
    run = agree(SW, workdir=tmp_path)
    _check(run, "min_kappa")
    _check(run, "min_recall", "weaker")
    _fail_printed(run)


def test_criterion5_flag_overrides_file(tmp_path):
    write_config(tmp_path, {"agreement": {"min_kappa": 0.6}})
    run = agree(SW, "--min-kappa", "0.1", workdir=tmp_path)
    assert _check(run, "min_kappa")["threshold"] == 0.1
    assert run.code == 0, run.explain()


def test_criterion5_typo_names_the_right_key(tmp_path):
    write_config(tmp_path, {"agreement": {"min_kapa": 0.6}})
    run = agree(SW, workdir=tmp_path)
    _exit2(run)
    assert "min_kappa" in run.out.stderr


def test_config_flag_points_at_a_file(tmp_path):
    (tmp_path / "cfg").mkdir()
    cfg = write_config(tmp_path / "cfg", {"agreement": {"min_kappa": 0.6}}, name="custom.toml")
    run = agree(SW, "--config", cfg, workdir=tmp_path)
    assert _check(run, "min_kappa")["threshold"] == 0.6


def test_unknown_table_name_is_exit2(tmp_path):
    write_config(tmp_path, {"agreemnt": {"min_kappa": 0.6}})
    _exit2(agree(SW, workdir=tmp_path))


def test_typo_in_another_commands_table_does_not_fail_agreement(tmp_path):
    """Reply section 2: keys are checked only in the tables a command reads."""
    write_config(tmp_path, {"labels_needed": {"sim": 3}, "position_bias": {"max_flip": 1}})
    run = agree(SW, workdir=tmp_path)
    assert run.code == 0, run.explain()


@pytest.mark.parametrize("table", ["labels", "agreement"])
def test_preset_in_agreement_tables_is_exit2(tmp_path, table):
    write_config(tmp_path, {table: {"preset": "strict"}})
    _exit2(agree(SW, workdir=tmp_path))


def test_broken_settings_file_now_fails_agreement(tmp_path):
    """The one compat edge the contract names: agreement reads the file now."""
    (tmp_path / "judgeproof.toml").write_text("[agreement\nmin_kappa = ", encoding="utf-8")
    _exit2(agree(SW, workdir=tmp_path))


BAD_FILE_VALUES = [
    ("agreement", "confidence", 95), ("agreement", "confidence", 1.0), ("agreement", "confidence", 0.5),
    ("agreement", "confidence", True), ("agreement", "reps", True), ("agreement", "reps", 2000.5),
    ("agreement", "seed", -1), ("agreement", "seed", 1.5), ("agreement", "seed", True),
    ("agreement", "min_kappa", 1.5), ("agreement", "min_kappa", "0.6"), ("agreement", "min_kappa", True),
    ("agreement", "min_recall", {"weaker": 80}), ("agreement", "min_recall", {"weaker": -0.1}),
    ("agreement", "min_recall", {"weaker": "high"}), ("agreement", "min_precision", {"weaker": 1.5}),
    ("agreement", "min_items", 0), ("agreement", "min_items", True), ("agreement", "within_humans", -0.1),
    ("agreement", "weights", "cubic"), ("agreement", "gate_basis", "upper"), ("agreement", "baseline_data", "some"),
    ("agreement", "max_kappa_drop", -0.05), ("agreement", "max_recall_drop", True),
    ("agreement", "baseline", "does-not-exist.json"),
    ("labels", "human_cols", "human"), ("labels", "case_sensitive", "no"), ("labels", "aliases", ["pass"]),
    ("labels", "label_order", "1,2,3"), ("labels", "missing_values", "NA"), ("labels", "id_col", 3),
]


@pytest.mark.parametrize("table,key,value", BAD_FILE_VALUES, ids=[f"{t}.{k}={v!r}" for t, k, v in BAD_FILE_VALUES])
def test_bad_file_value_is_exit2(tmp_path, table, key, value):
    """Wrong type or range (2.3); no bools as numbers; seed int >= 0 (reply section 6)."""
    write_config(tmp_path, {table: {key: value}})
    _exit2(agree(SW, workdir=tmp_path, reps=None))


BAD_FLAGS = [
    ["--confidence", "95"], ["--confidence", "1"], ["--confidence", "0.5"], ["--seed", "-1"],
    ["--min-kappa", "1.5"], ["--min-recall", "weaker=abc"], ["--min-recall", "weaker=80"],
    ["--min-recall", "weaker"], ["--min-precision", "weaker=-0.1"], ["--min-items", "0"],
    ["--weights", "cubic"], ["--gate-basis", "upper"], ["--baseline-data", "some"],
    ["--within-humans", "-0.1"], ["--reps", "0"],
]


@pytest.mark.parametrize("flags", BAD_FLAGS, ids=[" ".join(f) for f in BAD_FLAGS])
def test_bad_flag_value_is_exit2(tmp_path, flags):
    """0.2.0 gave a traceback with exit 1 or an always-failing gate for some of these (reply section 2)."""
    _exit2(agree(SW, *flags, workdir=tmp_path, reps=None))


# ---------------------------------------------------------------- reps rule (reply section 4)

@pytest.mark.parametrize("reps,confidence,code", [(400, "0.95", 0), (399, "0.95", 2), (100, "0.95", 2),
                                                  (2000, "0.99", 0), (1990, "0.99", 2), (210, "0.9", 0),
                                                  (190, "0.9", 2)])
def test_reps_floor_exit2_under_10_draws_per_tail(tmp_path, reps, confidence, code):
    run = agree(SW, "--confidence", confidence, workdir=tmp_path, reps=reps)
    assert run.out.crash is None and run.code == code, run.explain()


def _warning_lines(run):
    return [ln for ln in run.text.splitlines() if ln.lower().lstrip().startswith("warning")]


def test_reps_warning_under_50_draws_per_tail(tmp_path):
    ok = agree(SW, workdir=tmp_path, reps=2000)
    low = agree(SW, workdir=tmp_path, reps=1999)
    assert ok.code == 0 and low.code == 0, low.explain()
    assert len(_warning_lines(low)) == len(_warning_lines(ok)) + 1, \
        f"one more warning at 1999 reps (49.975 draws per tail)\n{_warning_lines(low)}"


# ---------------------------------------------------------------- criterion 6: other gates and options

def test_min_precision_gate(tmp_path):
    run = agree(SW, "--min-precision", "weaker=0.9", workdir=tmp_path)
    c = _check(run, "min_precision", "weaker")
    pl = run.report["all"]["per_label"]["weaker"]
    assert c["value"] == pl["precision"] and c["basis"] == "point" and c["threshold"] == 0.9
    assert c["passed"] is (pl["precision"] >= 0.9)
    if c["passed"]:
        assert run.code == 0, run.explain()
    else:
        _fail_printed(run)


def test_min_precision_label_not_in_data_is_exit2(tmp_path):
    _exit2(agree(SW, "--min-precision", "nosuch=0.5", workdir=tmp_path))


def test_min_items_counts_items_not_rows(tmp_path):
    p400 = single(tmp_path / "400.csv", pf_pairs(400, seed=5))
    _fail_printed(agree(p400, "--min-items", "500", workdir=tmp_path))
    assert agree(p400, "--min-items", "400", workdir=tmp_path).code == 0
    # 300 items x 2 rows each (long format): 600 rows, still 300 items.
    items = panel_items(300, seed=6)
    plong = long(tmp_path / "long.csv", items, rater=True)
    run = agree(plong, "--rater-col", "rater", "--min-items", "500", workdir=tmp_path)
    c = _check(run, "min_items")
    assert c["value"] == 300 and c["passed"] is False
    _fail_printed(run)


def test_gate_basis_lower_fails_where_point_passes(tmp_path):
    """A recall gate that passes by point estimate and fails by lower bound (criterion 6)."""
    pairs = [("fail", "fail")] * 17 + [("fail", "pass")] * 3 + pf_pairs(300, minority=0.0, acc=0.97, seed=7)
    path = single(tmp_path / "rare.csv", pairs)
    point = agree(path, "--min-recall", "fail=0.8", workdir=tmp_path)
    assert point.code == 0, point.explain()
    c = _check(point, "min_recall", "fail")
    assert c["basis"] == "point" and c["value"] == 0.85
    lower = agree(path, "--min-recall", "fail=0.8", "--gate-basis", "lower", workdir=tmp_path)
    c = _check(lower, "min_recall", "fail")
    rc = lower.report["all"]["per_label"]["fail"]["recall_ci"]
    assert c["basis"] == "lower" and c["value"] == rc[0] and rc[0] < 0.8
    _fail_printed(lower)


def test_gate_basis_does_not_touch_kappa_gates(tmp_path):
    run = agree(SW, "--min-kappa", "0.2", "--gate-basis", "point", workdir=tmp_path)
    c = _check(run, "min_kappa")
    assert c["basis"] == "lower" and c["value"] == run.report["all"]["kappa"]["ci"][0]


def test_confidence_099_is_wider_and_ci95_unchanged(tmp_path):
    base = agree(SW, workdir=tmp_path, reps=None)
    wide99 = agree(SW, "--confidence", "0.99", workdir=tmp_path, reps=None)
    for k in ("kappa", "agreement"):
        a, b = base.report["all"][k], wide99.report["all"][k]
        assert b["ci95"] == a["ci95"]
        assert b["ci"][0] <= a["ci"][0] and b["ci"][1] >= a["ci"][1] and b["ci"] != a["ci"]
    assert wide99.report["settings"]["confidence"] == 0.99


def test_confidence_is_recorded_on_each_check(tmp_path):
    """Reply section 2: a loosened gate shows in the report."""
    run = agree(SW, "--min-kappa", "0.1", "--confidence", "0.9", workdir=tmp_path)
    c = _check(run, "min_kappa")
    assert c["confidence"] == 0.9 and c["value"] == run.report["all"]["kappa"]["ci"][0]


def test_same_seed_gives_byte_identical_json(tmp_path):
    a = agree(SW, "--seed", "5", workdir=tmp_path)
    b = agree(SW, "--seed", "5", workdir=tmp_path)
    assert a.json_text == b.json_text


# ---------------------------------------------------------------- precedence and merging

def test_precedence_flag_over_file_over_default(tmp_path):
    assert agree(SW, workdir=tmp_path).report["settings"]["confidence"] == 0.95
    write_config(tmp_path, {"agreement": {"confidence": 0.9}})
    assert agree(SW, workdir=tmp_path).report["settings"]["confidence"] == 0.9
    assert agree(SW, "--confidence", "0.99", workdir=tmp_path, reps=2000).report["settings"]["confidence"] == 0.99


def test_threshold_tables_merge_by_label(tmp_path):
    write_config(tmp_path, {"agreement": {"min_recall": {"stronger": 0.5, "weaker": 0.9},
                                          "min_precision": {"stronger": 0.5}}})
    run = agree(SW, "--min-recall", "weaker=0.1", "--min-precision", "weaker=0.1", workdir=tmp_path)
    assert _check(run, "min_recall", "stronger")["threshold"] == 0.5
    assert _check(run, "min_recall", "weaker")["threshold"] == 0.1
    assert _check(run, "min_precision", "stronger")["threshold"] == 0.5
    assert _check(run, "min_precision", "weaker")["threshold"] == 0.1


def test_repeated_human_col_is_exactly_those_columns(tmp_path):
    """The argparse append trap: a default of ['human'] must not stay in the list."""
    path = wide(tmp_path / "w.csv", panel_items(150, seed=8))
    run = agree(path, "--human-col", "ann_1", "--human-col", "ann_2", workdir=tmp_path)
    assert run.code == 0, run.explain()
    assert run.report["dataset"]["human_cols"] == ["ann_1", "ann_2"]
    assert run.report["dataset"]["format"] == "wide"


def test_no_ignore_case_turns_file_setting_off(tmp_path):
    pairs = [("pass", "Pass"), ("Pass", "pass"), ("fail", "fail")] * 40
    path = single(tmp_path / "c.csv", pairs)
    write_config(tmp_path, {"labels": {"case_sensitive": False}})
    folded = agree(path, workdir=tmp_path)
    assert len(folded.report["all"]["labels"]) == 2
    off = agree(path, "--no-ignore-case", workdir=tmp_path)
    assert len(off.report["all"]["labels"]) == 3
    assert off.report["settings"]["case_sensitive"] is True


def test_settings_echo_every_setting_in_effect(tmp_path):
    run = agree(SW, workdir=tmp_path, reps=None)
    s = run.report["settings"]
    with_default = ["id_col", "human_cols", "judge_col", "case_sensitive", "confidence", "reps", "seed", "weights",
                    "gate_basis", "baseline_data"]
    missing = [k for k in with_default if k not in s]
    assert not missing, f"settings in effect missing from the report: {missing}"
    unknown = [k for k in s if k not in AGREEMENT_KEYS + LABELS_KEYS]
    assert not unknown, f"report settings has keys the contract doesn't define: {unknown}"
    assert s["confidence"] == 0.95 and s["reps"] == 2000 and s["seed"] == 0 and s["weights"] == "none"
    assert s["gate_basis"] == "point" and s["baseline_data"] == "same" and s["case_sensitive"] is True
    assert s["id_col"] == "id" and s["human_cols"] == ["human"] and s["judge_col"] == "judge"
    # Unset settings may be null or left out: no default margin (reply section 4), no default threshold.
    for k in ("max_kappa_drop", "max_recall_drop", "min_kappa", "min_weighted_kappa", "min_items", "within_humans",
              "baseline"):
        assert s.get(k) is None, f"{k} must have no default, report says {s.get(k)!r}"


# ---------------------------------------------------------------- exit codes

def test_undefined_kappa_with_a_gate_is_exit1_and_null(tmp_path):
    path = single(tmp_path / "one.csv", [("pass", "pass")] * 120)
    run = agree(path, "--min-kappa", "0.1", workdir=tmp_path)
    assert run.report is not None, f"report must be valid JSON (null, not NaN)\n{run.explain()}"
    assert run.report["all"]["kappa"]["value"] is None
    _fail_printed(run)


def test_within_humans_on_single_format_is_exit2(tmp_path):
    _exit2(agree(SW, "--within-humans", "0.1", workdir=tmp_path))


@pytest.mark.parametrize("content", [b"", b"id,human,judge\n", b"\xff\xfe\x00bad bytes", b"id;human;judge\n1;a;b\n"],
                         ids=["empty", "header-only", "not-utf8", "semicolons"])
def test_unreadable_input_is_exit2_not_a_crash(tmp_path, content):
    p = tmp_path / "bad.csv"
    p.write_bytes(content)
    _exit2(agree(p, workdir=tmp_path))


def test_csv_that_is_a_directory_is_exit2(tmp_path):
    (tmp_path / "dir.csv").mkdir()
    _exit2(agree(tmp_path / "dir.csv", workdir=tmp_path))


# ---------------------------------------------------------------- every setting changes the result (plan 4.7)

def _proj_kappa(r):
    return r.report["all"]["kappa"]["value"] if r.report else ("exit", r.code)


def _setting_cases(tmp_path):
    """key -> (csv, base flags, file tables, projection). The projection must differ with the setting."""
    d = {}
    rows = []
    for n, (h, j) in enumerate(pf_pairs(300, seed=9)):
        rows.append([f"r{n}", f"i{n // 3}", h, j, j if n % 4 else ("fail" if j == "pass" else "pass"), "r" + str(n % 2)])
    cols = write_csv(tmp_path / "cols.csv", ["id", "item", "human", "judge", "judge2", "who"], rows)
    gold = write_csv(tmp_path / "gold.csv", ["id", "human", "gold", "judge"],
                     [[f"i{n}", h, h if n % 3 else ("fail" if h == "pass" else "pass"), j]
                      for n, (h, j) in enumerate(pf_pairs(300, seed=10))])
    messy = single(tmp_path / "messy.csv", [("pass", "PASS"), ("PASS", "pass"), ("fail", "fail"), ("Fail", "fail")] * 50)
    unsure = single(tmp_path / "unsure.csv", pf_pairs(280, seed=11) + [("pass", "unsure")] * 20)
    scores = single(tmp_path / "scores.csv", [(h.replace("4", "5"), j.replace("4", "5"))
                                              for h, j in ordinal_pairs(400, seed=12)])
    dup = write_csv(tmp_path / "dup.csv", ["id", "rater", "human", "judge"],
                    [[f"i{n}", "a", h, j] for n, (h, j) in enumerate(pf_pairs(150, seed=13))]
                    + [["i0", "a", "pass", "pass"]])
    panel = wide(tmp_path / "panel.csv", panel_items(200, seed=14))
    rare = single(tmp_path / "rare.csv", [("fail", "fail")] * 17 + [("fail", "pass")] * 3
                  + pf_pairs(300, minority=0.0, acc=0.97, seed=7))

    def checks(r):
        return sorted((c["kind"], c.get("label"), c["passed"]) for c in r.checks()) if r.report else ("exit", r.code)

    d["id_col"] = (cols, [], {"labels": {"id_col": "item"}}, lambda r: r.report["all"]["n_ids"])
    d["human_cols"] = (gold, [], {"labels": {"human_cols": ["gold"]}}, _proj_kappa)
    d["judge_col"] = (cols, [], {"labels": {"judge_col": "judge2"}}, _proj_kappa)
    d["rater_col"] = (dup, [], {"labels": {"rater_col": "rater"}}, lambda r: r.code)
    d["case_sensitive"] = (messy, [], {"labels": {"case_sensitive": False}}, lambda r: r.report["all"]["labels"])
    d["aliases"] = (messy, [], {"labels": {"aliases": {"pass": ["PASS"]}}}, lambda r: r.report["all"]["labels"])
    d["label_order"] = (scores, ["--weights", "quadratic"], {"labels": {"label_order": ["1", "2", "3", "5"]}},
                        lambda r: r.report["all"]["kappa_weighted"]["value"] if r.report else ("exit", r.code))
    d["missing_values"] = (unsure, [], {"labels": {"missing_values": ["unsure"]}},
                           lambda r: r.report["dataset"]["skipped"])
    d["confidence"] = (SW, [], {"agreement": {"confidence": 0.9}}, lambda r: r.report["all"]["kappa"]["ci"])
    d["reps"] = (SW, [], {"agreement": {"reps": 800}}, lambda r: r.report["all"]["kappa"]["ci95"])
    d["seed"] = (SW, [], {"agreement": {"seed": 1}}, lambda r: r.report["all"]["kappa"]["ci95"])
    d["weights"] = (scores, [], {"agreement": {"weights": "linear"}}, lambda r: r.report["all"]["kappa_weighted"])
    d["min_kappa"] = (SW, [], {"agreement": {"min_kappa": 0.6}}, lambda r: r.code)
    d["min_weighted_kappa"] = (scores, ["--weights", "linear"], {"agreement": {"min_weighted_kappa": 0.99}},
                               lambda r: r.code)
    d["min_recall"] = (SW, [], {"agreement": {"min_recall": {"weaker": 0.5}}}, lambda r: r.code)
    d["min_precision"] = (SW, [], {"agreement": {"min_precision": {"weaker": 0.99}}}, lambda r: r.code)
    d["min_items"] = (SW, [], {"agreement": {"min_items": 5000}}, lambda r: r.code)
    d["within_humans"] = (panel, wide_flags(2), {"agreement": {"within_humans": 0.0}}, checks)
    d["gate_basis"] = (rare, ["--min-recall", "fail=0.8"], {"agreement": {"gate_basis": "lower"}}, lambda r: r.code)
    return d


SETTING_KEYS = ["id_col", "human_cols", "judge_col", "rater_col", "case_sensitive", "aliases", "label_order",
                "missing_values", "confidence", "reps", "seed", "weights", "min_kappa", "min_weighted_kappa",
                "min_recall", "min_precision", "min_items", "within_humans", "gate_basis"]


@pytest.mark.parametrize("key", SETTING_KEYS)
def test_every_setting_changes_the_result(tmp_path, key):
    """Plan 4.7. The baseline settings (baseline, max_*_drop, baseline_data) are covered in
    test_contract_agreement_baseline.py."""
    path, flags, tables, proj = _setting_cases(tmp_path)[key]
    reps = None if key == "reps" else 400     # the helper's --reps flag would beat the file's reps
    plain = agree(path, *flags, workdir=tmp_path, reps=reps)
    write_config(tmp_path, tables)
    changed = agree(path, *flags, workdir=tmp_path, reps=reps)
    assert plain.out.crash is None and changed.out.crash is None, changed.explain()
    assert proj(plain) != proj(changed), f"setting {key} = {tables} did not change the result: {proj(plain)!r}"
    (tmp_path / "judgeproof.toml").unlink()


def test_report_lists_only_checks_that_ran(tmp_path):
    run = agree(SW, "--min-kappa", "0.1", workdir=tmp_path)
    kinds = [c["kind"] for c in run.checks()]
    assert kinds == ["min_kappa"], kinds
    assert all(c["kind"] in CHECK_KINDS for c in run.checks())
    assert run.report["passed"] is True and run.code == 0
    json.dumps(run.report)
