# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The regression gate, `--baseline REPORT.json` (woqsi/ops#8: contract 2.4, 2.5, 3.3, reply sections 1, 3, 4, 6).

Acceptance criteria 4 (regression), 9 (a judge blank on items the baseline analysed exits 1) and
11 (`--baseline` with neither margin set exits 2); the fingerprint (canonical JSON lines, human labels
only, after normalisation); the settings-match rule; schema versions; the 1e-9 margin edge; labels with
fewer than 10 human labels are not compared; undefined kappa on either side.
"""
from __future__ import annotations

import json
import pathlib
import random

import pytest

from .qa.agree import agree, fingerprint, panel_items, pf_pairs, single, wide, wide_flags, write_config, write_csv

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests/corpus/agreement/golden_0.2.0.json").read_text(encoding="utf-8"))["commands"]
SW = ROOT / "tests/fixtures/mtbench_stronger_weaker.csv"


def _exit2(run):
    assert run.out.crash is None and run.code == 2, f"expected exit 2\n{run.explain()}"


def _fail(run, kind):
    assert run.code == 1 and "[FAIL]" in run.out.stdout, run.explain()
    assert run.failed(kind), f"expected a failed `{kind}` check, got {run.checks()}"


def _humans(n=300, seed=1):
    return [h for h, _ in pf_pairs(n, minority=0.35, acc=1.0, seed=seed)]


def _judge(humans, acc, seed):
    rnd = random.Random(seed)
    return [h if rnd.random() < acc else ("fail" if h == "pass" else "pass") for h in humans]


def _base(tmp_path, humans=None, acc=0.9, seed=2, name="base", flags=()):
    humans = humans or _humans()
    path = single(tmp_path / f"{name}.csv", list(zip(humans, _judge(humans, acc, seed))))
    run = agree(path, *flags, workdir=tmp_path)
    assert run.code == 0 and run.report, run.explain()
    return humans, run


# ---------------------------------------------------------------- criterion 4

def test_criterion4_same_file_passes(tmp_path):
    humans, base = _base(tmp_path)
    run = agree(tmp_path / "base.csv", "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert run.code == 0, run.explain()
    b = run.report["baseline"]
    assert b["fingerprint_match"] is True and b["kappa_drop"] == 0 and b["schema_version"] == "1"
    assert b["judgeproof_version"] == base.report["judgeproof_version"]
    assert pathlib.Path(b["path"]).name == base.json_path.name
    c = run.checks("baseline_kappa")
    assert len(c) == 1 and c[0]["passed"] is True and c[0]["threshold"] == 0.05


def test_criterion4_worse_judge_fails_and_names_the_drop(tmp_path):
    humans, base = _base(tmp_path)
    worse = single(tmp_path / "worse.csv", list(zip(humans, _judge(humans, 0.7, 3))))
    run = agree(worse, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path)
    _fail(run, "baseline_kappa")
    drop = base.report["all"]["kappa"]["value"] - run.report["all"]["kappa"]["value"]
    assert abs(run.report["baseline"]["kappa_drop"] - drop) < 1e-12
    assert abs(run.failed("baseline_kappa")[0]["value"] - drop) < 1e-12
    assert any(f"{drop:.2f}" in f or f"{drop:.3f}" in f for f in run.report["gate"]["failures"]), \
        "the failure says by how much"


def test_criterion4_different_human_labels_exit2_unless_any(tmp_path):
    humans, base = _base(tmp_path)
    other = list(humans)
    other[0] = "fail" if other[0] == "pass" else "pass"
    path = single(tmp_path / "other.csv", list(zip(other, _judge(other, 0.9, 2))))
    _exit2(agree(path, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path))
    run = agree(path, "--baseline", base.json_path, "--max-kappa-drop", "0.05", "--baseline-data", "any",
                workdir=tmp_path)
    assert run.code in (0, 1) and run.report["baseline"]["fingerprint_match"] is False, run.explain()


# ---------------------------------------------------------------- criterion 9 and 11

def test_criterion9_judge_blank_on_baseline_items_fails(tmp_path):
    """Eng O1 / QA O1: blank judge cells on the items it got wrong RAISE kappa; baseline_items must catch it."""
    humans, base = _base(tmp_path)
    judge = _judge(humans, 0.9, 2)
    blanked = [None if j != h else j for h, j in zip(humans, judge)]       # blank exactly the wrong answers
    n_blank = sum(j is None for j in blanked)
    path = single(tmp_path / "blank.csv", list(zip(humans, blanked)))
    run = agree(path, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert run.report and run.report["all"]["kappa"]["value"] > base.report["all"]["kappa"]["value"], \
        "the attack: kappa went UP"
    assert run.report["baseline"]["fingerprint_match"] is True, "fingerprint covers human labels only"
    _fail(run, "baseline_items")
    assert any(str(n_blank) in f for f in run.report["gate"]["failures"]), "the failure names the count"


def test_criterion9_one_blank_is_enough(tmp_path):
    humans, base = _base(tmp_path)
    judge = _judge(humans, 0.9, 2)
    judge[17] = None
    run = agree(single(tmp_path / "b1.csv", list(zip(humans, judge))), "--baseline", base.json_path,
                "--max-recall-drop", "0.5", workdir=tmp_path)
    _fail(run, "baseline_items")


def test_criterion11_baseline_needs_a_margin(tmp_path):
    humans, base = _base(tmp_path)
    run = agree(tmp_path / "base.csv", "--baseline", base.json_path, workdir=tmp_path)
    _exit2(run)


def test_margin_from_the_file_counts(tmp_path):
    humans, base = _base(tmp_path)
    write_config(tmp_path, {"agreement": {"baseline": str(base.json_path), "max_recall_drop": 0.1}})
    run = agree(tmp_path / "base.csv", workdir=tmp_path)
    assert run.code == 0 and run.checks("baseline_recall"), run.explain()
    assert not run.checks("baseline_kappa"), "a margin you didn't set is not checked"


# ---------------------------------------------------------------- margins and edges

def _recall_case(tmp_path, base_hits, cur_hits, margin="0.1"):
    """'fail' has exactly 10 human labels; the judge gets base_hits / cur_hits of them right."""
    humans = ["fail"] * 10 + ["pass"] * 190
    bj = ["fail"] * base_hits + ["pass"] * (10 - base_hits) + ["pass"] * 190
    cj = ["fail"] * cur_hits + ["pass"] * (10 - cur_hits) + ["pass"] * 190
    bp = single(tmp_path / "b.csv", list(zip(humans, bj)))
    base = agree(bp, workdir=tmp_path)
    cp = single(tmp_path / "c.csv", list(zip(humans, cj)))
    return agree(cp, "--baseline", base.json_path, "--max-recall-drop", margin, workdir=tmp_path)


def test_drop_equal_to_margin_passes_1e9_edge(tmp_path):
    """0.8 -> 0.7 is a drop of 0.10000000000000009; against 0.10 it must pass."""
    run = _recall_case(tmp_path, 8, 7)
    assert run.code == 0, run.explain()
    c = run.checks("baseline_recall", "fail")
    assert c and c[0]["passed"] is True
    assert abs(run.report["baseline"]["recall_drop"]["fail"] - 0.1) < 1e-9


def test_drop_over_margin_fails(tmp_path):
    _fail(_recall_case(tmp_path, 8, 6), "baseline_recall")


def test_labels_with_fewer_than_10_human_labels_are_not_compared(tmp_path):
    humans = ["rare"] * 9 + ["pass"] * 150 + ["fail"] * 41
    base = agree(single(tmp_path / "b.csv", list(zip(humans, humans))), workdir=tmp_path)
    cur = ["pass"] * 9 + humans[9:]
    run = agree(single(tmp_path / "c.csv", list(zip(humans, cur))), "--baseline", base.json_path,
                "--max-recall-drop", "0.1", workdir=tmp_path)
    assert not run.checks("baseline_recall", "rare"), "9 human labels: not compared"
    assert run.checks("baseline_recall", "fail") and run.checks("baseline_recall", "pass")
    assert run.code == 0, run.explain()


def test_baseline_label_missing_from_current_data_fails_closed(tmp_path):
    humans = ["unsure"] * 12 + ["pass"] * 150 + ["fail"] * 50
    base = agree(single(tmp_path / "b.csv", list(zip(humans, humans))), workdir=tmp_path)
    cur_h = ["pass"] * 162 + ["fail"] * 50
    run = agree(single(tmp_path / "c.csv", list(zip(cur_h, cur_h))), "--baseline", base.json_path,
                "--max-recall-drop", "0.1", "--baseline-data", "any", workdir=tmp_path)
    assert run.code == 1 and "[FAIL]" in run.out.stdout, run.explain()


def test_baseline_kappa_undefined_skips_with_warning(tmp_path):
    humans = ["pass"] * 200
    base = agree(single(tmp_path / "b.csv", list(zip(humans, humans))), workdir=tmp_path)
    assert base.report["all"]["kappa"]["value"] is None
    cur = ["pass"] * 190 + ["fail"] * 10
    run = agree(single(tmp_path / "c.csv", list(zip(humans, cur))), "--baseline", base.json_path,
                "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert run.code == 0, run.explain()
    assert not run.failed("baseline_kappa")
    plain = agree(single(tmp_path / "c.csv", list(zip(humans, cur))), workdir=tmp_path)

    def n_warn(r):
        return sum(ln.lower().lstrip().startswith("warning") for ln in r.text.splitlines())
    assert n_warn(run) > n_warn(plain), "skipping the kappa comparison is announced"


def test_current_kappa_undefined_fails(tmp_path):
    humans = ["pass"] * 200
    bj = ["pass"] * 190 + ["fail"] * 10
    base = agree(single(tmp_path / "b.csv", list(zip(humans, bj))), workdir=tmp_path)
    run = agree(single(tmp_path / "c.csv", list(zip(humans, humans))), "--baseline", base.json_path,
                "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert run.code == 1 and "[FAIL]" in run.out.stdout, run.explain()


def test_small_baseline_run_warns_under_200_items(tmp_path):
    humans, base = _base(tmp_path, humans=_humans(150))
    plain = agree(tmp_path / "base.csv", workdir=tmp_path)
    run = agree(tmp_path / "base.csv", "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path)
    def n_warn(r):   # the contract doesn't say where the warning lives: count every warning line printed
        return sum(ln.lower().lstrip().startswith("warning") for ln in r.text.splitlines())
    assert n_warn(run) > n_warn(plain), "n_items < 200 with --baseline: the noise warning (reply section 4)"


# ---------------------------------------------------------------- settings must match (QA A1, reply section 3)

DRIFT = {
    "aliases": ({}, {"labels": {"aliases": {"pass": ["ok"]}}}),
    "case_sensitive": ({}, {"labels": {"case_sensitive": False}}),
    "missing_values": ({}, {"labels": {"missing_values": ["unsure"]}}),
}


@pytest.mark.parametrize("name", DRIFT)
def test_label_setting_drift_is_exit2_unless_any(tmp_path, name):
    humans = _humans()
    judge = _judge(humans, 0.85, 4)
    judge[:15] = ["unsure"] * 10 + ["ok"] * 5
    path = single(tmp_path / "d.csv", list(zip(humans, judge)))
    base = agree(path, workdir=tmp_path)
    assert base.code == 0, base.explain()
    write_config(tmp_path, DRIFT[name][1])
    _exit2(agree(path, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path))
    ok = agree(path, "--baseline", base.json_path, "--max-kappa-drop", "0.05", "--baseline-data", "any",
               workdir=tmp_path)
    assert ok.code in (0, 1), ok.explain()


def test_missing_values_drift_cannot_hide_a_judge_regression(tmp_path):
    """The attack the rule stops: turn the judge's 'unsure' into blanks; with the ids still analysed
    from the human side the fingerprint matches, so only the settings check catches it."""
    humans = _humans()
    judge = _judge(humans, 0.95, 5)
    base = agree(single(tmp_path / "b.csv", list(zip(humans, judge))), workdir=tmp_path)
    worse = list(judge)
    for i in range(0, 60, 2):
        worse[i] = "unsure"
    cp = single(tmp_path / "c.csv", list(zip(humans, worse)))
    write_config(tmp_path, {"labels": {"missing_values": ["unsure"]}})
    run = agree(cp, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert run.code != 0, f"a judge that went 'unsure' on 30 items must not pass\n{run.explain()}"


def test_label_order_drift_with_weights_is_exit2(tmp_path):
    rnd = random.Random(6)
    hs = [str(rnd.randint(1, 5)) for _ in range(300)]
    js = [h if rnd.random() < 0.7 else str(min(5, max(1, int(h) + rnd.choice([-1, 1])))) for h in hs]
    path = single(tmp_path / "s.csv", list(zip(hs, js)))
    base = agree(path, "--weights", "quadratic", "--label-order", "1,2,3,4,5", workdir=tmp_path)
    _exit2(agree(path, "--weights", "quadratic", "--label-order", "1,2,3,4,5,6", "--baseline", base.json_path,
                 "--max-kappa-drop", "0.05", workdir=tmp_path))
    same = agree(path, "--weights", "quadratic", "--label-order", "1,2,3,4,5", "--baseline", base.json_path,
                 "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert same.code == 0 and same.report["baseline"]["kappa_weighted_drop"] == 0, same.explain()


@pytest.mark.parametrize("base_w,cur_w", [("quadratic", "none"), ("none", "quadratic"), ("linear", "quadratic")])
def test_weights_mismatch_is_exit2_both_directions(tmp_path, base_w, cur_w):
    rnd = random.Random(7)
    hs = [str(rnd.randint(1, 5)) for _ in range(300)]
    path = single(tmp_path / "s.csv", list(zip(hs, hs)))
    base = agree(path, "--weights", base_w, workdir=tmp_path)
    assert base.code == 0, base.explain()
    _exit2(agree(path, "--weights", cur_w, "--baseline", base.json_path, "--max-kappa-drop", "0.05",
                 workdir=tmp_path))


# ---------------------------------------------------------------- the baseline file itself

def _edited(tmp_path, base, **changes):
    data = json.loads(base.json_path.read_text())
    for k, v in changes.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    p = tmp_path / "edited.json"
    p.write_text(json.dumps(data))
    return p


@pytest.mark.parametrize("changes", [{"schema_version": "2"}, {"schema_version": "99"},
                                     {"tool": "judgeproof input check"}, {"tool": None}],
                         ids=["schema-2", "schema-99", "wrong-tool", "no-tool"])
def test_unsupported_baseline_is_exit2(tmp_path, changes):
    humans, base = _base(tmp_path)
    run = agree(tmp_path / "base.csv", "--baseline", _edited(tmp_path, base, **changes), "--max-kappa-drop", "0.05",
                "--baseline-data", "any", workdir=tmp_path)
    _exit2(run)


def test_newer_schema_says_regenerate(tmp_path):
    humans, base = _base(tmp_path)
    run = agree(tmp_path / "base.csv", "--baseline", _edited(tmp_path, base, schema_version="2"),
                "--max-kappa-drop", "0.05", workdir=tmp_path)
    _exit2(run)
    assert "regenerate" in run.out.stderr.lower()


@pytest.mark.parametrize("content", ["not json", "[]", "{}", "null"])
def test_unreadable_baseline_is_exit2(tmp_path, content):
    (tmp_path / "base.csv").write_text("id,human,judge\n" + "".join(f"i{n},pass,pass\n" for n in range(50)))
    p = tmp_path / "bad.json"
    p.write_text(content)
    _exit2(agree(tmp_path / "base.csv", "--baseline", p, "--max-kappa-drop", "0.05", workdir=tmp_path))


def test_missing_or_directory_baseline_is_exit2(tmp_path):
    humans, base = _base(tmp_path)
    _exit2(agree(tmp_path / "base.csv", "--baseline", tmp_path / "nope.json", "--max-kappa-drop", "0.05",
                 workdir=tmp_path))
    (tmp_path / "dir.json").mkdir()
    _exit2(agree(tmp_path / "base.csv", "--baseline", tmp_path / "dir.json", "--max-kappa-drop", "0.05",
                 workdir=tmp_path))


def test_input_check_report_is_not_a_baseline(tmp_path):
    fix = ROOT / "tests/fixtures"
    from .qa.cli import judgeproof

    judgeproof("input", "check", "--run", fix / "support_run.json", "--packet",
               fix / "captures/inspect-history/0006-chat_completions.request.json", "--json", tmp_path / "ic.json")
    assert (tmp_path / "ic.json").is_file()
    _exit2(agree(SW, "--baseline", tmp_path / "ic.json", "--max-kappa-drop", "0.05", "--baseline-data", "any",
                 workdir=tmp_path))


def test_legacy_020_report_only_with_baseline_data_any(tmp_path):
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(GOLDEN["mtbench-sw"]["json"]))
    _exit2(agree(SW, "--baseline", p, "--max-kappa-drop", "0.05", workdir=tmp_path))
    run = agree(SW, "--baseline", p, "--max-kappa-drop", "0.05", "--baseline-data", "any", workdir=tmp_path)
    assert run.code == 0, run.explain()
    assert run.report["baseline"]["kappa_drop"] == 0
    assert run.report["baseline"]["fingerprint_match"] is False


# ---------------------------------------------------------------- the fingerprint

def test_fingerprint_is_canonical_json_of_human_labels(tmp_path):
    """Reply O6: sha256 of json.dumps([id, sorted(labels)], ensure_ascii=False, separators=(',', ':')) per item,
    items sorted by id, joined by newline; human labels only, after normalisation; items with 1+ label."""
    items = panel_items(120, humans=3, seed=8)
    items[3] = ((None, None, None), "pass")       # no human label: not in the fingerprint
    items[4] = (("pass", "fail", None), None)      # judge blank: still in it
    items[5] = (("PASS", " pass ", None), "pass")
    path = wide(tmp_path / "w.csv", items)
    write_config(tmp_path, {"labels": {"aliases": {"pass": ["PASS"]}}})
    run = agree(path, *wide_flags(3), workdir=tmp_path)
    assert run.code == 0, run.explain()
    want = {f"t{n:05d}": [("pass" if h.strip() in ("PASS", "pass") else h.strip()) for h in hs if h is not None]
            for n, (hs, _j) in enumerate(items)}
    assert run.report["dataset"]["fingerprint"] == fingerprint(want)


def test_fingerprint_long_format_and_unicode_ids(tmp_path):
    rows = [["é-1", "r1", "pass", "pass"], ["é-1", "r2", "fail", "pass"], ["日本", "r1", "fail", "fail"],
            ["a\tb", "r1", "pass", "fail"]] + [[f"i{n:03d}", "r1", h, j] for n, (h, j) in enumerate(pf_pairs(110))]
    path = write_csv(tmp_path / "l.csv", ["id", "rater", "human", "judge"], rows)
    run = agree(path, "--rater-col", "rater", workdir=tmp_path)
    assert run.code == 0, run.explain()
    want = {}
    for i, _r, h, _j in rows:
        want.setdefault(i, []).append(h)
    assert run.report["dataset"]["fingerprint"] == fingerprint(want)


def test_fingerprint_ignores_row_order_whitespace_groups_and_judge(tmp_path):
    humans = _humans(200)
    judge = _judge(humans, 0.9, 9)
    a = agree(single(tmp_path / "a.csv", list(zip(humans, judge))), workdir=tmp_path)
    rows = list(zip([f"t{n:05d}" for n in range(200)], humans, judge))
    random.Random(1).shuffle(rows)
    b_path = write_csv(tmp_path / "b.csv", ["id", "human", "judge", "topic"],
                       [[i, f"  {h} ", _j2, "x"] for i, h, _j2 in rows])
    b = agree(b_path, "--group", "topic", workdir=tmp_path)
    c = agree(single(tmp_path / "c.csv", list(zip(humans, _judge(humans, 0.5, 10)))), workdir=tmp_path)
    assert a.report["dataset"]["fingerprint"] == b.report["dataset"]["fingerprint"] == c.report["dataset"]["fingerprint"]
    run = agree(b_path, "--group", "topic", "--baseline", a.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path)
    assert run.code == 0 and run.report["baseline"]["fingerprint_match"] is True, run.explain()


def test_fingerprint_cannot_be_forged_with_a_pipe(tmp_path):
    """QA A2: labels ['a|b'] and ['a', 'b'] must hash differently."""
    rows1 = [["x", "r1", "a", "a"], ["x", "r2", "b", "a"]] + [[f"i{n}", "r1", "a", "a"] for n in range(120)]
    rows2 = [["x", "r1", "a|b", "a"]] + [[f"i{n}", "r1", "a", "a"] for n in range(120)]
    p1 = write_csv(tmp_path / "p1.csv", ["id", "rater", "human", "judge"], rows1)
    p2 = write_csv(tmp_path / "p2.csv", ["id", "rater", "human", "judge"], rows2)
    a = agree(p1, "--rater-col", "rater", workdir=tmp_path)
    b = agree(p2, "--rater-col", "rater", workdir=tmp_path)
    assert a.report["dataset"]["fingerprint"] != b.report["dataset"]["fingerprint"]
    _exit2(agree(p2, "--rater-col", "rater", "--baseline", a.json_path, "--max-kappa-drop", "0.5", workdir=tmp_path))


def test_display_spelling_flip_in_the_judge_does_not_break_the_lookup(tmp_path):
    """QA A6: humans write 'Pass'; the judge moves from 'PASS' to 'pass'. Same labels after folding."""
    humans = ["Pass"] * 120 + ["fail"] * 80
    base = agree(single(tmp_path / "b.csv", list(zip(humans, ["PASS"] * 120 + ["fail"] * 80))), "--ignore-case",
                 workdir=tmp_path)
    run = agree(single(tmp_path / "c.csv", list(zip(humans, ["pass"] * 120 + ["fail"] * 80))), "--ignore-case",
                "--baseline", base.json_path, "--max-recall-drop", "0.1", "--max-kappa-drop", "0.05",
                workdir=tmp_path)
    assert run.code == 0, run.explain()


# ---------------------------------------------------------------- smaller-sample attacks (fail or exit 2, never pass)

def test_dropping_hard_items_entirely_changes_the_fingerprint(tmp_path):
    humans, base = _base(tmp_path)
    judge = _judge(humans, 0.9, 2)
    keep = [(h, j) for h, j in zip(humans, judge) if h == j]
    ids = [f"t{n:05d}" for n, (h, j) in enumerate(zip(humans, judge)) if h == j]
    path = single(tmp_path / "kept.csv", keep, ids=ids)
    _exit2(agree(path, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp_path))


def test_blanking_human_labels_on_hard_items_changes_the_fingerprint(tmp_path):
    humans, base = _base(tmp_path)
    judge = _judge(humans, 0.9, 2)
    hb = [None if h != j else h for h, j in zip(humans, judge)]
    _exit2(agree(single(tmp_path / "hb.csv", list(zip(hb, judge))), "--baseline", base.json_path,
                 "--max-kappa-drop", "0.05", workdir=tmp_path))


def test_regression_gate_reads_all_rows_not_groups(tmp_path):
    humans, base = _base(tmp_path)
    worse = single(tmp_path / "w.csv", list(zip(humans, _judge(humans, 0.7, 3))),
                   extra={"topic": ["all"] * 10 + ["x"] * (len(humans) - 10)})
    run = agree(worse, "--group", "topic", "--baseline", base.json_path, "--max-kappa-drop", "0.05",
                workdir=tmp_path)
    _fail(run, "baseline_kappa")


# ---------------------------------------------------------------- every baseline setting changes the result

def test_baseline_settings_change_the_result(tmp_path):
    humans, base = _base(tmp_path)
    worse = single(tmp_path / "w.csv", list(zip(humans, _judge(humans, 0.8, 3))))
    other_h = list(humans)
    other_h[0] = "fail" if other_h[0] == "pass" else "pass"
    other = single(tmp_path / "o.csv", list(zip(other_h, _judge(other_h, 0.9, 2))))
    no_base = agree(worse, workdir=tmp_path)
    write_config(tmp_path, {"agreement": {"baseline": str(base.json_path), "max_kappa_drop": 0.01}})
    tight = agree(worse, workdir=tmp_path)
    write_config(tmp_path, {"agreement": {"baseline": str(base.json_path), "max_kappa_drop": 0.9}})
    loose = agree(worse, workdir=tmp_path)
    write_config(tmp_path, {"agreement": {"baseline": str(base.json_path), "max_recall_drop": 0.01}})
    recall = agree(worse, workdir=tmp_path)
    write_config(tmp_path, {"agreement": {"baseline": str(base.json_path), "max_recall_drop": 0.9}})
    recall_loose = agree(worse, workdir=tmp_path)
    write_config(tmp_path, {"agreement": {"baseline": str(base.json_path), "max_kappa_drop": 0.9,
                                          "baseline_data": "any"}})
    anyd = agree(other, workdir=tmp_path)
    assert no_base.code == 0 and not no_base.checks("baseline_kappa"), "baseline: off by default"
    assert tight.code == 1 and loose.code == 0, (tight.explain(), loose.explain())
    assert recall.code == 1 and recall_loose.code == 0, (recall.explain(), recall_loose.explain())
    assert anyd.code == 0, anyd.explain()
