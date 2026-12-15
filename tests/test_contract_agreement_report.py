# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The `agreement` JSON report, schema "1" (woqsi/ops#8 contract 2.4 and reply section 6.4).

Acceptance criteria 7 (a group named `all` gates on all rows) and 8 (the report is a contract: it validates
against the shipped `agreement.schema.json`, carries schema_version "1", and holds no NaN).
"""
from __future__ import annotations

import pathlib

from .qa.agree import (
    CHECK_KINDS,
    agree,
    no_nan_anywhere,
    ordinal_pairs,
    panel_items,
    pf_pairs,
    schema_path,
    single,
    wide,
    wide_flags,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/corpus/agreement/data"
SW = ROOT / "tests/fixtures/mtbench_stronger_weaker.csv"
TOP = {"schema_version", "tool", "judgeproof_version", "passed", "settings", "dataset", "all", "groups", "gate",
       "baseline"}
DATASET = {"format", "human_cols", "rater_col", "n_rows_read", "n_items", "n_items_multi", "n_human_labels",
           "skipped", "label_order", "fingerprint"}
CHECK_FIELDS = {"kind", "label", "basis", "threshold", "value", "passed", "detail", "confidence"}


def _variety(tmp_path):
    """Runs that between them use every block of the report."""
    runs = {}
    runs["plain"] = agree(SW, workdir=tmp_path)
    runs["gates"] = agree(SW, "--min-kappa", "0.6", "--min-recall", "weaker=0.5", "--min-precision", "weaker=0.2",
                          "--min-items", "50", "--gate-basis", "lower", workdir=tmp_path)
    runs["groups"] = agree(ROOT / "tests/fixtures/mtbench_binary.csv", "--group", "category", workdir=tmp_path)
    runs["weighted"] = agree(single(tmp_path / "s.csv", ordinal_pairs(300, seed=1)), "--weights", "quadratic",
                             "--min-weighted-kappa", "0.5", workdir=tmp_path)
    runs["panel"] = agree(DATA / "panel_wide.csv", *wide_flags(3), "--within-humans", "0.2", workdir=tmp_path)
    runs["undefined"] = agree(single(tmp_path / "u.csv", [("pass", "pass")] * 50), "--min-kappa", "0.1",
                              workdir=tmp_path)
    base = runs["plain"]
    runs["baseline"] = agree(SW, "--baseline", base.json_path, "--max-kappa-drop", "0.05", "--max-recall-drop", "0.1",
                             workdir=tmp_path)
    return runs


def test_top_level_fields_and_versions(tmp_path):
    import judgeproof

    for name, run in _variety(tmp_path).items():
        rep = run.report
        assert rep is not None, f"{name}: no valid JSON report\n{run.explain()}"
        assert TOP <= set(rep), f"{name}: missing {TOP - set(rep)}"
        assert rep["schema_version"] == "1" and rep["tool"] == "judgeproof agreement"
        assert rep["judgeproof_version"] == judgeproof.__version__
        assert rep["passed"] is (run.code == 0), f"{name}: passed={rep['passed']} but exit {run.code}"
        assert DATASET <= set(rep["dataset"]), f"{name}: dataset missing {DATASET - set(rep['dataset'])}"
        assert isinstance(rep["gate"]["failures"], list) and isinstance(rep["gate"]["checks"], list)
        assert len(rep["gate"]["failures"]) == sum(c["passed"] is False for c in rep["gate"]["checks"])
        for c in rep["gate"]["checks"]:
            assert CHECK_FIELDS <= set(c), f"{name}: check missing {CHECK_FIELDS - set(c)}"
            assert c["kind"] in CHECK_KINDS and c["basis"] in ("point", "lower")
        if name != "baseline":
            assert rep["baseline"] is None


def test_no_nan_anywhere(tmp_path):
    """Reply O4: an undefined number is null, never NaN or Infinity."""
    for name, run in _variety(tmp_path).items():
        assert run.json_text is not None, f"{name}: no report\n{run.explain()}"
        for token in ("NaN", "Infinity"):
            assert token not in run.json_text, f"{name}: bare {token} in the JSON"
        assert not no_nan_anywhere(run.report)


def test_undefined_numbers_are_null(tmp_path):
    run = _variety(tmp_path)["undefined"]
    a = run.report["all"]
    assert a["kappa"]["value"] is None
    assert a["kappa"]["ci95"] in (None, [None, None]) and a["kappa"]["ci"] in (None, [None, None])
    assert a["warnings"], "the reason for a null goes in warnings"


def test_schema_file_ships_and_validates_every_output(tmp_path):
    import json

    import jsonschema

    path = schema_path()
    assert path is not None, "agreement.schema.json must ship next to report.schema.json (contract 2.4)"
    schema = json.loads(path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema) if "2020-12" in schema.get("$schema", "") else \
        jsonschema.validators.validator_for(schema)(schema)
    for name, run in _variety(tmp_path).items():
        errors = sorted(validator.iter_errors(run.report), key=lambda e: list(e.path))
        assert not errors, f"{name}: {errors[0].message} at {list(errors[0].path)}"


def test_per_report_fields(tmp_path):
    runs = _variety(tmp_path)
    a = runs["gates"].report["all"]
    for k in ("agreement", "kappa"):
        assert set(a[k]) >= {"value", "ci", "ci95"}
    for lab, pl in a["per_label"].items():
        assert {"human_count", "judge_count", "precision", "recall", "recall_ci", "precision_ci"} <= set(pl), lab
    assert a["kappa_weighted"] is None and a["human_baseline"] is None
    kw = runs["weighted"].report["all"]["kappa_weighted"]
    assert set(kw) >= {"value", "ci", "ci95", "weights"}
    hb = runs["panel"].report["all"]["human_baseline"]
    assert set(hb) >= {"n_items_overlap", "n_pairs_human_human", "metric", "alpha_human_human", "alpha_judge_human",
                       "alpha_difference", "agreement_human_human", "agreement_judge_human"}
    for k in ("alpha_human_human", "alpha_judge_human", "alpha_difference", "agreement_human_human",
              "agreement_judge_human"):
        assert set(hb[k]) >= {"value", "ci", "ci95"}, k


def test_label_with_no_support_has_null_ci(tmp_path):
    """A label the judge never gives: precision and its CI are null; a label no human gives: recall null."""
    pairs = pf_pairs(200, minority=0.3, acc=1.0, seed=2) + [("unsure", "pass")] * 10 + [("pass", "maybe")] * 5
    rep = agree(single(tmp_path / "s.csv", pairs), workdir=tmp_path).report
    pl = rep["all"]["per_label"]
    assert pl["unsure"]["precision"] is None and pl["unsure"]["precision_ci"] is None
    assert pl["maybe"]["recall"] is None and pl["maybe"]["recall_ci"] is None


def test_groups_have_the_same_shape_as_all(tmp_path):
    rep = _variety(tmp_path)["groups"].report
    assert rep["groups"], "every group goes under `groups`"
    for g, r in rep["groups"].items():
        assert set(r) == set(rep["all"]), f"group {g}: {set(r) ^ set(rep['all'])}"


# ---------------------------------------------------------------- criterion 7: reserved group names

def test_criterion7_group_named_all_gates_on_all_rows(tmp_path):
    """QA O4 / Eng O2: in 0.2.0 a group named `all` replaced the real report and the gate passed (false pass)."""
    run = agree(DATA / "groups_reserved.csv", "--group", "topic", "--min-kappa", "0.6", workdir=tmp_path)
    assert run.code == 1 and "[FAIL]" in run.out.stdout, run.explain()
    rep = run.report
    assert rep["all"]["n_rows"] == 400 and rep["groups"]["all"]["n_rows"] == 80
    c = [c for c in rep["gate"]["checks"] if c["kind"] == "min_kappa"][0]
    assert c["value"] == rep["all"]["kappa"]["ci"][0]


def test_criterion7_without_json_too(tmp_path):
    from .qa.cli import judgeproof

    r = judgeproof("agreement", DATA / "groups_reserved.csv", "--group", "topic", "--min-kappa", "0.6", cwd=tmp_path)
    assert r.code == 1, r.explain()


def test_colliding_group_names_skip_the_legacy_copy_and_warn(tmp_path):
    run = agree(DATA / "groups_reserved.csv", "--group", "topic", workdir=tmp_path)
    assert run.code == 0, "no exit 2 for reserved names (reply O2)\n" + run.explain()
    rep = run.report
    assert set(rep["groups"]) == {"all", "tool", "dataset", "gate", "writing"}
    assert rep["tool"] == "judgeproof agreement" and "fingerprint" in rep["dataset"] and "checks" in rep["gate"]
    assert rep["all"]["n_rows"] == 400
    assert "writing" in rep and rep["writing"] == rep["groups"]["writing"], "a legacy copy when there is no collision"
    warn = [ln for ln in run.text.splitlines() if ln.lower().lstrip().startswith("warning")]
    for g in ("tool", "dataset"):
        assert any(f"'{g}'" in ln or f'"{g}"' in ln or f"`{g}`" in ln for ln in warn), f"no warning for group {g!r}"


def test_group_values_that_are_new_keys_work_as_in_020(tmp_path):
    pairs = pf_pairs(200, seed=3)
    path = single(tmp_path / "g.csv", pairs, extra={"topic": ["settings", "passed"] * 100})
    run = agree(path, "--group", "topic", "--min-kappa", "0.3", workdir=tmp_path)
    assert run.code in (0, 1) and run.report and isinstance(run.report["passed"], bool), run.explain()
    assert isinstance(run.report["settings"], dict) and "confidence" in run.report["settings"]


def test_wide_panel_report_counts(tmp_path):
    items = panel_items(150, humans=2, seed=4)
    rep = agree(wide(tmp_path / "w.csv", items), *wide_flags(2), workdir=tmp_path).report
    assert rep["dataset"]["n_items"] == 150 and rep["all"]["n_rows"] == 300 and rep["dataset"]["n_items_multi"] == 150
