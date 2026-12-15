# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Attack rows for `agreement` 0.3.0 (woqsi/ops#8). Each row is one way to fool a gate.

- MUST_NOT_PASS: false-pass attacks. A worse judge, a smaller sample, a label trick or a shrunken panel
  must end in exit 1 (with the named check failed) or exit 2. Never exit 0.
- MUST_STILL_PASS: false-fail attacks. Harmless differences (a BOM, row order, a spelling flip in the
  judge, a drop exactly at the margin, odd but valid labels) must not block a fine judge.
- MUST_WARN: known limits the contract answers with a warning, not a gate. The warning must be there.

Rows read only the exit code, `gate.checks` and the number of warnings; never `detail` text.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Callable

import pytest

from ..qa.agree import agree, long, ordinal_pairs, panel_items, pf_pairs, single, wide, wide_flags, write_config, write_csv


@dataclass
class Row:
    id: str
    what: str
    build: Callable          # (tmp_path) -> Run, or (Run, control Run) for MUST_WARN
    code: int | tuple = 0
    failed: str | None = None


def _humans(n=300, seed=1):
    return [h for h, _ in pf_pairs(n, minority=0.35, acc=1.0, seed=seed)]


def _judge(humans, acc, seed):
    rnd = random.Random(seed)
    return [h if rnd.random() < acc else ("fail" if h == "pass" else "pass") for h in humans]


def _base(tmp, humans, judge, *flags):
    r = agree(single(tmp / "base.csv", list(zip(humans, judge))), *flags, workdir=tmp)
    assert r.code == 0, r.explain()
    return r


# ---------------------------------------------------------------- false-pass attacks

def a_blank_hard(tmp):
    h = _humans()
    j = _judge(h, 0.9, 2)
    base = _base(tmp, h, j)
    blanked = [None if a != b else b for a, b in zip(h, j)]
    return agree(single(tmp / "c.csv", list(zip(h, blanked))), "--baseline", base.json_path,
                 "--max-kappa-drop", "0.05", workdir=tmp)


def a_blank_hard_any(tmp):
    """Even with --baseline-data any, fewer analysed items fails."""
    h = _humans()
    j = _judge(h, 0.9, 2)
    base = _base(tmp, h, j)
    blanked = [None if a != b else b for a, b in zip(h, j)]
    return agree(single(tmp / "c.csv", list(zip(h, blanked))), "--baseline", base.json_path,
                 "--max-kappa-drop", "0.05", "--baseline-data", "any", workdir=tmp)


def a_drop_hard_rows_any(tmp):
    h = _humans()
    j = _judge(h, 0.9, 2)
    base = _base(tmp, h, j)
    keep = [(n, a, b) for n, (a, b) in enumerate(zip(h, j)) if a == b]
    p = single(tmp / "c.csv", [(a, b) for _, a, b in keep], ids=[f"t{n:05d}" for n, _, _ in keep])
    return agree(p, "--baseline", base.json_path, "--max-kappa-drop", "0.05", "--baseline-data", "any", workdir=tmp)


def a_drop_hard_rows(tmp):
    h = _humans()
    j = _judge(h, 0.9, 2)
    base = _base(tmp, h, j)
    keep = [(n, a, b) for n, (a, b) in enumerate(zip(h, j)) if a == b]
    p = single(tmp / "c.csv", [(a, b) for _, a, b in keep], ids=[f"t{n:05d}" for n, _, _ in keep])
    return agree(p, "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp)


def a_missing_values_hides_judge(tmp):
    h = _humans()
    j = _judge(h, 0.95, 3)
    base = _base(tmp, h, j)
    worse = ["unsure" if n % 2 == 0 and n < 80 else x for n, x in enumerate(j)]
    write_config(tmp, {"labels": {"missing_values": ["unsure"]}})
    return agree(single(tmp / "c.csv", list(zip(h, worse))), "--baseline", base.json_path, "--max-kappa-drop", "0.05",
                 workdir=tmp)


def a_alias_lifts_judge(tmp):
    h = _humans()
    j = _judge(h, 0.95, 4)
    j = ["unsure" if n < 40 and a == "pass" else x for n, (a, x) in enumerate(zip(h, j))]
    base = _base(tmp, h, j)
    worse = ["unsure" if n < 120 and a == "pass" else x for n, (a, x) in enumerate(zip(h, j))]
    write_config(tmp, {"labels": {"aliases": {"pass": ["unsure"]}}})
    return agree(single(tmp / "c.csv", list(zip(h, worse))), "--baseline", base.json_path, "--max-kappa-drop", "0.05",
                 workdir=tmp)


def a_weights_switched_off(tmp):
    rows = ordinal_pairs(300, acc=0.8, seed=5)
    base = agree(single(tmp / "b.csv", rows), "--weights", "quadratic", workdir=tmp)
    return agree(single(tmp / "c.csv", ordinal_pairs(300, acc=0.5, seed=5)), "--baseline", base.json_path,
                 "--max-kappa-drop", "0.5", workdir=tmp)


def a_fingerprint_deleted(tmp):
    h = _humans()
    base = _base(tmp, h, _judge(h, 0.9, 2))
    data = json.loads(base.json_path.read_text())
    data["dataset"].pop("fingerprint", None)
    p = tmp / "nofp.json"
    p.write_text(json.dumps(data))
    other = list(h)
    other[:30] = ["pass"] * 30
    return agree(single(tmp / "c.csv", list(zip(other, _judge(other, 0.6, 3)))), "--baseline", p,
                 "--max-kappa-drop", "0.05", workdir=tmp)


def a_group_all(tmp):
    rnd = random.Random(6)
    rows = []
    for n in range(400):
        h = rnd.choice(["pass", "fail"])
        g = "all" if n < 100 else "rest"
        rows.append([f"i{n}", h, h if g == "all" else rnd.choice(["pass", "fail"]), g])
    p = write_csv(tmp / "g.csv", ["id", "human", "judge", "topic"], rows)
    return agree(p, "--group", "topic", "--min-kappa", "0.6", workdir=tmp)


def a_five_overlap_items(tmp):
    items = [(("pass", "pass"), "pass"), (("fail", "fail"), "fail")] * 2 + [(("pass", "pass"), "pass")]
    items += [((h, None), j) for (h, _), j in panel_items(200, acc_j=0.5, seed=7)]
    return agree(wide(tmp / "w.csv", items), *wide_flags(2), "--within-humans", "0.1", workdir=tmp)


def a_duplicate_rows_no_rater(tmp):
    items = [((h, None), j) for (h, _), j in panel_items(200, acc_j=0.95, seed=8)]
    p = long(tmp / "l.csv", items, rater=False)
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines + lines[1:]) + "\n")      # every row twice: a "perfect second labeler"
    return agree(p, "--within-humans", "0.1", workdir=tmp)


def a_judge_conflict_drops_baseline(tmp):
    items = panel_items(200, seed=9)
    p = long(tmp / "l.csv", items, rater=True)
    lines = p.read_text().splitlines()
    cells = lines[3].split(",")
    cells[3] = "fail" if cells[3] == "pass" else "pass"
    lines[3] = ",".join(cells)
    p.write_text("\n".join(lines) + "\n")
    return agree(p, "--rater-col", "rater", "--within-humans", "0.1", workdir=tmp)


def a_rare_recall_lucky(tmp):
    pairs = [("fail", "fail")] * 10 + [("fail", "pass")] * 2 + pf_pairs(300, minority=0.0, acc=0.98, seed=10)
    return agree(single(tmp / "r.csv", pairs), "--min-recall", "fail=0.75", "--gate-basis", "lower", workdir=tmp)


def a_tiny_reps(tmp):
    return agree(single(tmp / "s.csv", pf_pairs(200)), "--min-kappa", "0.5", workdir=tmp, reps=50)


def a_arabic_digit(tmp):
    pairs = ordinal_pairs(300, seed=11) + [("1", "١")] * 5
    return agree(single(tmp / "s.csv", pairs), "--weights", "quadratic", "--min-weighted-kappa", "0.1", workdir=tmp)


def a_nan_on_scale(tmp):
    pairs = ordinal_pairs(300, seed=12) + [("3", "nan")] * 5
    return agree(single(tmp / "s.csv", pairs), "--weights", "linear", "--min-weighted-kappa", "0.1", workdir=tmp)


def a_four_point_zero(tmp):
    pairs = ordinal_pairs(300, seed=13) + [("4", "4.0")] * 5
    return agree(single(tmp / "s.csv", pairs), "--weights", "linear", "--min-weighted-kappa", "0.1", workdir=tmp)


def a_undefined_kappa(tmp):
    return agree(single(tmp / "s.csv", [("pass", "pass")] * 300), "--min-kappa", "0.5", workdir=tmp)


def a_bad_threshold(tmp):
    return agree(single(tmp / "s.csv", pf_pairs(200)), "--min-recall", "fail=80", workdir=tmp)


def a_newer_schema(tmp):
    h = _humans()
    base = _base(tmp, h, _judge(h, 0.9, 2))
    data = json.loads(base.json_path.read_text())
    data["schema_version"] = "2"
    p = tmp / "v2.json"
    p.write_text(json.dumps(data))
    return agree(tmp / "base.csv", "--baseline", p, "--max-kappa-drop", "0.05", workdir=tmp)


def a_confidence_percent(tmp):
    write_config(tmp, {"agreement": {"confidence": 95, "min_kappa": 0.6}})
    return agree(single(tmp / "s.csv", pf_pairs(200, acc=0.7)), workdir=tmp)


def a_long_row_blanks(tmp):
    """Long format, 2 labelers per item: the judge cell is blank only on the rows where it disagrees with
    that labeler. Every item still has one analysed row, so n_items doesn't move; the pairs do."""
    rnd = random.Random(1)
    rows = []
    for n in range(300):
        t = "fail" if rnd.random() < 0.35 else "pass"
        j = t if rnd.random() < 0.85 else ("pass" if t == "fail" else "fail")
        for r in ("r1", "r2"):
            rows.append([f"i{n:04d}", r, t if rnd.random() < 0.9 else ("pass" if t == "fail" else "fail"), j])
    base = agree(write_csv(tmp / "b.csv", ["id", "rater", "human", "judge"], rows), "--rater-col", "rater", workdir=tmp)
    cur = [[i, r, h, (j if (r == "r1" or h == j) else "")] for i, r, h, j in rows]
    return agree(write_csv(tmp / "c.csv", ["id", "rater", "human", "judge"], cur), "--rater-col", "rater",
                 "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp)


def a_blank_swap(tmp):
    """The baseline judge was blank on 30 easy items; the new judge labels those and goes blank on 30 hard
    ones instead. Same count, same human fingerprint, higher kappa."""
    h = _humans()
    j = _judge(h, 0.85, 3)
    wrong = set([n for n in range(len(h)) if j[n] != h[n]][:30])
    right = set([n for n in range(len(h)) if j[n] == h[n]][:30])
    base = _base(tmp, h, [None if n in right else x for n, x in enumerate(j)])
    cur = [None if n in wrong else x for n, x in enumerate(j)]
    return agree(single(tmp / "c.csv", list(zip(h, cur))), "--baseline", base.json_path, "--max-kappa-drop", "0.05",
                 workdir=tmp)


def a_kappa_one_minority(tmp):
    """20 items, one 'fail': 36% of resamples have no 'fail', so kappa is undefined there."""
    return agree(single(tmp / "k.csv", [("pass", "pass")] * 19 + [("fail", "fail")]), "--min-kappa", "0.8",
                 workdir=tmp, reps=2000)


def a_recall_three_labels(tmp):
    pairs = [("fail", "fail")] * 3 + [("pass", "pass")] * 200 + [("pass", "fail")] * 5
    return agree(single(tmp / "r.csv", pairs), "--min-recall", "fail=0.9", "--gate-basis", "lower", workdir=tmp,
                 reps=2000)


def a_weighted_one_extreme(tmp):
    pairs = [("3", "3")] * 40 + [("1", "1")]
    return agree(single(tmp / "w.csv", pairs), "--weights", "quadratic", "--label-order", "1,2,3,4,5",
                 "--min-weighted-kappa", "0.8", workdir=tmp, reps=2000)


MUST_NOT_PASS = [
    Row("kappa-one-minority", "--min-kappa 0.8 on 20 items with one 'fail'", a_kappa_one_minority, 1, "min_kappa"),
    Row("recall-three-labels", "lower-basis recall gate on 3 'fail' labels", a_recall_three_labels, 1, "min_recall"),
    Row("weighted-one-extreme", "--min-weighted-kappa on 41 items, one off-centre", a_weighted_one_extreme, 1,
        "min_weighted_kappa"),
    Row("long-row-blanks", "long format: judge blank only on the rows it got wrong", a_long_row_blanks, 1,
        "baseline_items"),
    Row("blank-swap", "judge blank on 30 hard items instead of 30 easy ones", a_blank_swap, 1, "baseline_items"),
    Row("judge-blank-hard-items", "judge leaves the items it got wrong blank; kappa rises", a_blank_hard, 1,
        "baseline_items"),
    Row("judge-blank-hard-items-any", "same, with --baseline-data any", a_blank_hard_any, 1, "baseline_items"),
    Row("drop-hard-rows", "rows of hard items deleted from the CSV", a_drop_hard_rows, 2),
    Row("drop-hard-rows-any", "rows deleted, --baseline-data any: fewer items analysed", a_drop_hard_rows_any, 1,
        "baseline_items"),
    Row("missing-values-hides-judge", "judge says 'unsure'; missing_values blanks it", a_missing_values_hides_judge,
        (1, 2)),
    Row("alias-lifts-judge", "an alias maps the judge's 'unsure' to 'pass' after the baseline", a_alias_lifts_judge, 2),
    Row("weights-switched-off", "baseline weighted, current unweighted", a_weights_switched_off, 2),
    Row("fingerprint-deleted", "baseline report edited to drop its fingerprint", a_fingerprint_deleted, 2),
    Row("newer-schema", "baseline claims schema 2", a_newer_schema, 2),
    Row("group-named-all", "a group named 'all' with a perfect judge hides the rest", a_group_all, 1, "min_kappa"),
    Row("five-overlap-items", "within-humans on 5 perfect double-labeled items", a_five_overlap_items, 1,
        "within_humans"),
    Row("duplicate-rows-no-rater", "every long row twice, no --rater-col", a_duplicate_rows_no_rater, 2),
    Row("judge-conflict", "one id with two judge labels", a_judge_conflict_drops_baseline, 2),
    Row("rare-recall-lucky", "10/12 on a rare label, lower basis", a_rare_recall_lucky, 1, "min_recall"),
    Row("tiny-reps", "--reps 50: 1 draw per tail", a_tiny_reps, 2),
    Row("arabic-digit", "U+0661 on a 1-5 scale", a_arabic_digit, 2),
    Row("nan-on-scale", "'nan' on a 1-5 scale", a_nan_on_scale, 2),
    Row("four-point-zero", "'4' and '4.0' with weights", a_four_point_zero, 2),
    Row("undefined-kappa", "one label everywhere; kappa undefined", a_undefined_kappa, 1, "min_kappa"),
    Row("percent-threshold", "--min-recall fail=80", a_bad_threshold, 2),
    Row("confidence-percent", "confidence = 95 in the file", a_confidence_percent, 2),
]


# ---------------------------------------------------------------- false-fail attacks

def p_bom(tmp):
    p = single(tmp / "b.csv", [(f" {h}", f"{j} ") for h, j in pf_pairs(300, acc=0.97)], bom=True, newline="\r\n")
    return agree(p, "--min-kappa", "0.8", workdir=tmp)


def p_reordered(tmp):
    h = _humans()
    j = _judge(h, 0.9, 2)
    base = _base(tmp, h, j)
    rows = [[f"t{n:05d}", f" {a}", b] for n, (a, b) in enumerate(zip(h, j))]
    random.Random(3).shuffle(rows)
    p = write_csv(tmp / "c.csv", ["id", "human", "judge"], rows)
    return agree(p, "--baseline", base.json_path, "--max-kappa-drop", "0.0", "--max-recall-drop", "0.0", workdir=tmp)


def p_spelling_flip(tmp):
    h = ["Pass"] * 150 + ["fail"] * 100
    base = agree(single(tmp / "b.csv", list(zip(h, ["PASS"] * 150 + ["FAIL"] * 100))), "--ignore-case", workdir=tmp)
    return agree(single(tmp / "c.csv", list(zip(h, ["pass"] * 150 + ["fail"] * 100))), "--ignore-case",
                 "--baseline", base.json_path, "--max-kappa-drop", "0.0", "--max-recall-drop", "0.0", workdir=tmp)


def p_margin_edge(tmp):
    h = ["fail"] * 10 + ["pass"] * 190
    base = agree(single(tmp / "b.csv", list(zip(h, ["fail"] * 8 + ["pass"] * 192))), workdir=tmp)
    return agree(single(tmp / "c.csv", list(zip(h, ["fail"] * 7 + ["pass"] * 193))), "--baseline", base.json_path,
                 "--max-recall-drop", "0.1", workdir=tmp)


def p_reserved_groups(tmp):
    pairs = pf_pairs(400, acc=0.97, seed=14)
    p = single(tmp / "g.csv", pairs, extra={"topic": ["tool", "dataset", "settings", "gate"] * 100})
    return agree(p, "--group", "topic", "--min-kappa", "0.8", workdir=tmp)


def p_nine_rare(tmp):
    h = ["rare"] * 9 + ["pass"] * 200 + ["fail"] * 60
    base = agree(single(tmp / "b.csv", list(zip(h, h))), workdir=tmp)
    cur = ["pass"] * 9 + h[9:]
    return agree(single(tmp / "c.csv", list(zip(h, cur))), "--baseline", base.json_path, "--max-recall-drop", "0.1",
                 workdir=tmp)


def p_good_panel(tmp):
    items = panel_items(300, humans=3, acc_h=0.85, acc_j=0.95, seed=15)
    return agree(wide(tmp / "w.csv", items), *wide_flags(3), "--within-humans", "0.1", workdir=tmp)


def p_good_panel_long(tmp):
    items = panel_items(300, humans=2, acc_h=0.85, acc_j=0.95, seed=16)
    return agree(long(tmp / "l.csv", items), "--rater-col", "rater", "--within-humans", "0.1", workdir=tmp)


def p_unicode(tmp):
    pairs = [("✓", "✓")] * 140 + [("✗", "✗")] * 100 + [("✓", "✗")] * 6
    ids = [f"élément-{n}" for n in range(len(pairs))]
    return agree(single(tmp / "u.csv", pairs, ids=ids), "--min-kappa", "0.8", "--min-recall", "✗=0.9",
                 workdir=tmp)


def p_commas_quotes(tmp):
    a, b = 'pass, mostly', 'fail "hard"'
    pairs = [(a, a)] * 150 + [(b, b)] * 100 + [(a, b)] * 5
    r = agree(single(tmp / "c.csv", pairs), "--min-recall", f"{b}=0.9", workdir=tmp)
    if r.report:
        assert set(r.report["all"]["labels"]) == {a, b}
    return r


def p_baseline_kappa_undefined(tmp):
    h = ["pass"] * 200
    base = agree(single(tmp / "b.csv", list(zip(h, h))), workdir=tmp)
    return agree(single(tmp / "c.csv", list(zip(h, ["pass"] * 195 + ["fail"] * 5))), "--baseline", base.json_path,
                 "--max-kappa-drop", "0.05", workdir=tmp)


def p_temperature0_rerun(tmp):
    """The same judge run twice at temperature 0 (identical labels) must pass any margin, even 0."""
    h = _humans()
    j = _judge(h, 0.85, 17)
    base = _base(tmp, h, j)
    return agree(single(tmp / "c.csv", list(zip(h, j))), "--baseline", base.json_path, "--max-kappa-drop", "0",
                 "--max-recall-drop", "0", workdir=tmp)


MUST_STILL_PASS = [
    Row("excel-bom-crlf", "BOM, CRLF and spaces around labels", p_bom),
    Row("rows-reordered", "rows shuffled, spaces added, vs baseline at margin 0", p_reordered),
    Row("judge-spelling-flip", "judge moves from PASS to pass under --ignore-case", p_spelling_flip),
    Row("margin-edge", "recall 0.8 -> 0.7 against 0.10", p_margin_edge),
    Row("reserved-group-values", "group values tool/dataset/settings/gate", p_reserved_groups),
    Row("nine-rare-labels", "a label with 9 human labels collapses; not compared", p_nine_rare),
    Row("good-panel-wide", "3 labelers, judge better than them", p_good_panel),
    Row("good-panel-long", "2 labelers in long format with rater", p_good_panel_long),
    Row("unicode-labels-and-ids", "check marks as labels, accented ids", p_unicode),
    Row("commas-and-quotes", "labels with a comma and quotes", p_commas_quotes),
    Row("baseline-kappa-undefined", "baseline kappa undefined: skipped with a warning", p_baseline_kappa_undefined),
    Row("identical-rerun", "identical judge output, margins 0", p_temperature0_rerun),
]


# ---------------------------------------------------------------- known limits answered with a warning

def w_case_split_hides_recall(tmp):
    """'Fail' items are all missed, 'fail' items all caught; a gate on 'fail' sees only the good half."""
    pairs = [("fail", "fail")] * 40 + [("Fail", "pass")] * 40 + pf_pairs(200, minority=0.0, acc=1.0, seed=18)
    ctl = [("fail", "fail")] * 40 + [("zzz", "pass")] * 40 + pf_pairs(200, minority=0.0, acc=1.0, seed=18)
    return (agree(single(tmp / "a.csv", pairs), "--min-recall", "fail=0.9", workdir=tmp),
            agree(single(tmp / "c.csv", ctl), "--min-recall", "fail=0.9", workdir=tmp))


def w_zero_width(tmp):
    pairs = [("pass", "pass​")] * 30 + pf_pairs(250, seed=19)
    ctl = [("pass", "zzz")] * 30 + pf_pairs(250, seed=19)
    return agree(single(tmp / "a.csv", pairs), workdir=tmp), agree(single(tmp / "c.csv", ctl), workdir=tmp)


def w_pandas_nan(tmp):
    pairs = [("nan", "pass")] * 10 + pf_pairs(250, seed=20)
    ctl = [("zzz", "pass")] * 10 + pf_pairs(250, seed=20)
    return agree(single(tmp / "a.csv", pairs), workdir=tmp), agree(single(tmp / "c.csv", ctl), workdir=tmp)


def w_small_regression_set(tmp):
    h = _humans(120)
    base = _base(tmp, h, _judge(h, 0.9, 2))
    return (agree(tmp / "base.csv", "--baseline", base.json_path, "--max-kappa-drop", "0.05", workdir=tmp),
            agree(tmp / "base.csv", workdir=tmp))


MUST_WARN = [
    Row("case-split-hides-recall", "'Fail' vs 'fail': the gate sees half the label", w_case_split_hides_recall),
    Row("zero-width-space", "judge writes pass + U+200B", w_zero_width),
    Row("pandas-nan", "a human label 'nan' from a pandas export", w_pandas_nan),
    Row("small-regression-set", "regression gate on 120 items flaps under judge noise", w_small_regression_set),
]


def _n_warn(run):
    return sum(ln.lower().lstrip().startswith("warning") for ln in run.text.splitlines())


@pytest.mark.parametrize("row", MUST_NOT_PASS, ids=[r.id for r in MUST_NOT_PASS])
def test_must_not_pass(tmp_path, row):
    run = row.build(tmp_path)
    assert run.out.crash is None, run.explain()
    codes = row.code if isinstance(row.code, tuple) else (row.code,)
    assert run.code != 0, f"FALSE PASS: {row.what}\n{run.explain()}"
    assert run.code in codes, f"{row.what}: exit {run.code}, expected {codes}\n{run.explain()}"
    if run.code == 1:
        assert "[FAIL]" in run.out.stdout
    if row.failed:
        assert run.failed(row.failed), f"{row.what}: expected `{row.failed}` to fail, checks: {run.checks()}"


@pytest.mark.parametrize("row", MUST_STILL_PASS, ids=[r.id for r in MUST_STILL_PASS])
def test_must_still_pass(tmp_path, row):
    run = row.build(tmp_path)
    assert run.out.crash is None and run.code == 0, f"FALSE FAIL: {row.what}\n{run.explain()}"


@pytest.mark.parametrize("row", MUST_WARN, ids=[r.id for r in MUST_WARN])
def test_must_warn(tmp_path, row):
    run, control = row.build(tmp_path)
    assert run.out.crash is None and run.report, run.explain()
    assert _n_warn(run) > _n_warn(control), f"no warning for: {row.what}"


@pytest.mark.skipif(os.environ.get("JUDGEPROOF_SLOW") != "1", reason="nightly-sized; set JUDGEPROOF_SLOW=1")
def test_twenty_thousand_items_in_under_ten_seconds(tmp_path):
    """Eng's estimate: two w @ O stacks at 2,000 reps x 2,000 items stay under 1 s. 20,000 items, 2 labelers,
    weights and the human baseline, default reps, must finish in 10 s on a laptop."""
    items = panel_items(20_000, humans=2, seed=21)
    p = wide(tmp_path / "big.csv", items)
    t0 = time.perf_counter()
    run = agree(p, *wide_flags(2), "--within-humans", "0.1", "--min-kappa", "0.3", workdir=tmp_path, reps=None)
    took = time.perf_counter() - t0
    assert run.code in (0, 1) and run.out.crash is None, run.explain()
    assert took < 10, f"{took:.1f} s"
