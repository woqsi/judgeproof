# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Input formats and label matching for `agreement` 0.3.0 (woqsi/ops#8 contract 2.2, 3.1, 3.4 and the reply).

- single / wide / long formats, the rater column, duplicate and conflict rules, `missing_values`,
  skipped counts in input rows, the BOM (`utf-8-sig`);
- acceptance criterion 3 (messy labels), aliases and their errors, case folding with the display
  spelling taken from human labels only (code-point ties), normalisation of every named label,
  collision warnings that never merge (case, inner whitespace, NFKC, numbers, Unicode Cf characters),
  and the ASCII-decimal rule for numeric labels.
Warnings are checked without their wording: a case with the problem must print more warnings than the
same data without it.
"""
from __future__ import annotations

import pathlib

import pytest

from .qa.agree import agree, long, panel_items, pf_pairs, single, wide, wide_flags, write_config, write_csv

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/corpus/agreement/data"


def _ok(run):
    assert run.out.crash is None and run.code == 0 and run.report, run.explain()
    return run.report


def _exit2(run):
    assert run.out.crash is None and run.code == 2, f"expected exit 2\n{run.explain()}"


def _warnings(run):
    rep = run.report or {}
    return list((rep.get("all") or {}).get("warnings") or []) + [
        ln for ln in run.text.splitlines() if ln.lower().lstrip().startswith("warning")]


# ---------------------------------------------------------------- formats

def test_three_formats_same_numbers():
    """Criterion 2, last sentence: the same panel in wide and long (with rater) format gives the same numbers."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        w = _ok(agree(DATA / "panel_wide.csv", *wide_flags(3), workdir=d, reps=None))
        lr = _ok(agree(DATA / "panel_long_rater.csv", "--rater-col", "rater", workdir=d, reps=None))
        ln = _ok(agree(DATA / "panel_long_norater.csv", workdir=d, reps=None))
    assert w["dataset"]["format"] == "wide" and lr["dataset"]["format"] == "long" and ln["dataset"]["format"] == "long"
    for other in (lr, ln):
        for k in ("n_rows", "n_ids", "labels", "confusion_rows_human_cols_judge", "per_label"):
            assert other["all"][k] == w["all"][k], k
        for k in ("agreement", "kappa"):
            assert other["all"][k]["value"] == w["all"][k]["value"] and other["all"][k]["ci95"] == w["all"][k]["ci95"]
    assert w["all"]["human_baseline"] is not None
    hb_w, hb_l = w["all"]["human_baseline"], lr["all"]["human_baseline"]
    for k in ("alpha_human_human", "alpha_judge_human", "alpha_difference"):
        assert hb_l[k]["value"] == hb_w[k]["value"] and hb_l[k]["ci95"] == hb_w[k]["ci95"], k
    assert ln["all"]["human_baseline"] is None, "long format without --rater-col: no human baseline (reply A3)"


def test_dataset_counts_and_skipped_input_rows(tmp_path):
    items = [(("pass", "pass", None), "pass"), (("fail", None, None), "fail"), ((None, None, None), "pass"),
             (("pass", "fail", "pass"), None), (("fail", "fail", None), "pass")] + panel_items(100, humans=3, seed=1)
    path = wide(tmp_path / "w.csv", items)
    rep = _ok(agree(path, *wide_flags(3), workdir=tmp_path))
    ds = rep["dataset"]
    analysed = [it for it in items if it[1] is not None and any(h is not None for h in it[0])]
    assert ds["n_rows_read"] == len(items)
    assert ds["n_items"] == len(analysed) == rep["all"]["n_ids"]
    assert ds["n_human_labels"] == sum(sum(h is not None for h in hs) for hs, _ in analysed) == rep["all"]["n_rows"]
    assert ds["n_items_multi"] == sum(sum(h is not None for h in hs) >= 2 for hs, _ in analysed)
    assert ds["skipped"] == {"no_judge_label": 1, "no_human_label": 1}


def test_skipped_counts_are_input_rows_in_long_format(tmp_path):
    rows = [["a", "r1", "pass", ""], ["a", "r2", "fail", ""], ["b", "r1", "", "pass"]]
    rows += [[f"i{n}", "r1", h, j] for n, (h, j) in enumerate(pf_pairs(120, seed=2))]
    path = write_csv(tmp_path / "l.csv", ["id", "rater", "human", "judge"], rows)
    run = agree(path, "--rater-col", "rater", workdir=tmp_path)
    assert _ok(run)["dataset"]["skipped"] == {"no_judge_label": 2, "no_human_label": 1}
    assert "skipped 3 row(s)" in run.out.stdout


def test_wide_with_repeated_ids_is_exit2(tmp_path):
    path = write_csv(tmp_path / "w.csv", ["id", "ann_1", "ann_2", "judge"],
                     [["a", "pass", "pass", "pass"], ["a", "fail", "pass", "pass"]]
                     + [[f"i{n}", h, h, j] for n, (h, j) in enumerate(pf_pairs(50))])
    _exit2(agree(path, *wide_flags(2), workdir=tmp_path))


def test_rater_col_catches_a_duplicate_row(tmp_path):
    items = panel_items(150, seed=3)
    path = long(tmp_path / "l.csv", items, rater=True)
    text = path.read_text().splitlines()
    path.write_text("\n".join(text + [text[5]]) + "\n")
    _exit2(agree(path, "--rater-col", "rater", workdir=tmp_path))


def test_long_without_rater_col_warns_and_has_no_human_baseline(tmp_path):
    items = panel_items(150, seed=4)
    path = long(tmp_path / "l.csv", items, rater=False)
    run = agree(path, workdir=tmp_path)
    rep = _ok(run)
    assert rep["all"]["human_baseline"] is None
    assert any("rater-col" in w for w in _warnings(run)), "the warning says to pass --rater-col"
    within = agree(path, "--within-humans", "0.1", workdir=tmp_path)
    _exit2(within)
    assert "rater-col" in within.out.stderr


def test_conflicting_judge_labels_keep_pairs_but_no_baseline(tmp_path):
    items = panel_items(150, seed=5)
    path = long(tmp_path / "l.csv", items, rater=True)
    lines = path.read_text().splitlines()
    first = lines[1].split(",")
    first[3] = "fail" if first[3] == "pass" else "pass"   # this row's judge label now differs from its twin
    lines[1] = ",".join(first)
    path.write_text("\n".join(lines) + "\n")
    run = agree(path, "--rater-col", "rater", workdir=tmp_path)
    rep = _ok(run)
    assert rep["all"]["human_baseline"] is None
    assert rep["all"]["n_rows"] == 300 and rep["all"]["kappa"]["value"] is not None
    assert any(first[0] in w for w in _warnings(run)), "the warning names the id"
    _exit2(agree(path, "--rater-col", "rater", "--within-humans", "0.1", workdir=tmp_path))


def test_small_item_count_warns_in_wide_format(tmp_path):
    """Reply section 2: warn on n_items < 100 in every format (40 items x 3 labelers = 120 pairs)."""
    small = agree(wide(tmp_path / "s.csv", panel_items(40, humans=3, seed=6)), *wide_flags(3), workdir=tmp_path)
    big = agree(wide(tmp_path / "b.csv", panel_items(400, humans=3, seed=6)), *wide_flags(3), workdir=tmp_path)
    assert any("40" in w for w in _ok(small)["all"]["warnings"])
    assert len(_warnings(small)) > len(_warnings(big))


def test_excel_bom_and_crlf_read_like_plain(tmp_path):
    a = _ok(agree(DATA / "small_plain.csv", workdir=tmp_path))
    b = _ok(agree(DATA / "excel_export.csv", workdir=tmp_path))
    for k in ("n_rows", "labels", "confusion_rows_human_cols_judge"):
        assert a["all"][k] == b["all"][k]
    assert a["all"]["kappa"]["ci95"] == b["all"]["kappa"]["ci95"]


def test_missing_values_setting_blanks_those_spellings(tmp_path):
    pairs = pf_pairs(200, seed=7) + [("N/A", "pass")] * 6 + [("pass", "N/A")] * 4
    path = single(tmp_path / "m.csv", pairs)
    plain = agree(path, workdir=tmp_path)
    assert "N/A" in _ok(plain)["all"]["labels"], "N/A is a label unless listed in missing_values"
    write_config(tmp_path, {"labels": {"missing_values": ["N/A"]}})
    rep = _ok(agree(path, workdir=tmp_path))
    assert "N/A" not in rep["all"]["labels"]
    assert rep["dataset"]["skipped"] == {"no_judge_label": 4, "no_human_label": 6}


@pytest.mark.parametrize("marker", ["nan", "None", "NULL", "n/a", "NA"])
def test_label_that_looks_like_a_missing_marker_warns(tmp_path, marker):
    base = pf_pairs(200, seed=8)
    bad = agree(single(tmp_path / "bad.csv", base + [(marker, "pass")] * 5), workdir=tmp_path)
    good = agree(single(tmp_path / "good.csv", base + [("zzz", "pass")] * 5), workdir=tmp_path)
    assert marker in _ok(bad)["all"]["labels"], "never treated as missing by default"
    assert len(_warnings(bad)) > len(_warnings(_ok(good) and good))


# ---------------------------------------------------------------- criterion 3 and aliases

MESSY = DATA / "passfail_messy.csv"


def test_criterion3_plain_run_keeps_spellings_and_warns(tmp_path):
    run = agree(MESSY, workdir=tmp_path)
    rep = _ok(run)
    assert {"pass", "Pass", "PASS"} <= set(rep["all"]["labels"]), "no merge without aliases or --ignore-case"
    assert any("Pass" in w and "pass" in w for w in _warnings(run)), "the warning names the colliding spellings"


def test_criterion3_ignore_case_merges(tmp_path):
    rep = _ok(agree(MESSY, "--ignore-case", workdir=tmp_path))
    assert len(rep["all"]["labels"]) == 2
    assert len([lab for lab in rep["dataset"]["label_order"] if lab.casefold() == "pass"]) == 1


def test_criterion3_aliases_merge(tmp_path):
    write_config(tmp_path, {"labels": {"aliases": {"pass": ["Pass", "PASS"], "fail": ["Fail", "FAIL"]}}})
    rep = _ok(agree(MESSY, workdir=tmp_path))
    assert sorted(rep["all"]["labels"]) == ["fail", "pass"]
    assert sorted(rep["dataset"]["label_order"]) == ["fail", "pass"]


def test_canonical_is_a_spelling_of_itself(tmp_path):
    path = single(tmp_path / "a.csv", [("pass", "ok"), ("ok", "pass"), ("fail", "fail")] * 40)
    write_config(tmp_path, {"labels": {"aliases": {"pass": ["ok"]}}})
    assert sorted(_ok(agree(path, workdir=tmp_path))["all"]["labels"]) == ["fail", "pass"]


ALIAS_ERRORS = {
    "spelling-under-two-canonicals": {"pass": ["ok"], "good": ["ok"]},
    "canonical-is-another-spelling": {"pass": ["ok"], "ok": ["fine"]},
    "chain": {"a": ["b"], "b": ["c"]},
    "empty-spelling": {"pass": [""]},
    "whitespace-spelling": {"pass": ["   "]},
}


@pytest.mark.parametrize("name", ALIAS_ERRORS)
def test_alias_errors_are_exit2(tmp_path, name):
    write_config(tmp_path, {"labels": {"aliases": ALIAS_ERRORS[name]}})
    _exit2(agree(MESSY, workdir=tmp_path))


def test_alias_keys_that_fold_together_are_exit2_when_folding(tmp_path):
    write_config(tmp_path, {"labels": {"aliases": {"Pass": ["ok"], "pass": ["fine"]}, "case_sensitive": False}})
    _exit2(agree(MESSY, workdir=tmp_path))


def test_alias_keys_that_fold_together_are_fine_case_sensitive(tmp_path):
    write_config(tmp_path, {"labels": {"aliases": {"Pass": ["ok"], "pass": ["fine"]}}})
    assert agree(MESSY, workdir=tmp_path).code == 0


def test_display_spelling_comes_from_human_labels_only(tmp_path):
    """Reply A6: key = casefold; display = most frequent HUMAN spelling; the judge can't rename a label."""
    pairs = [("Pass", "PASS")] * 30 + [("pass", "PASS")] * 20 + [("fail", "fail")] * 50
    rep = _ok(agree(single(tmp_path / "d.csv", pairs), "--ignore-case", workdir=tmp_path))
    assert sorted(rep["all"]["labels"]) == ["Pass", "fail"]
    assert "Pass" in rep["all"]["per_label"]


def test_display_spelling_tie_breaks_by_code_point(tmp_path):
    pairs = [("pass", "pass")] * 20 + [("Pass", "pass")] * 20 + [("fail", "fail")] * 60
    rep = _ok(agree(single(tmp_path / "t.csv", pairs), "--ignore-case", workdir=tmp_path))
    assert "Pass" in rep["all"]["labels"], "'P' (U+0050) sorts before 'p' (U+0070)"


def test_named_labels_are_normalised_like_data(tmp_path):
    """Reply A7: --min-recall, --min-precision, label_order and the file tables go through strip/fold/alias."""
    pairs = [("Pass", "pass")] * 60 + [("fail", "FAIL")] * 40 + [("fail", "pass")] * 10
    path = single(tmp_path / "n.csv", pairs)
    folded = agree(path, "--ignore-case", "--min-recall", "PASS=0.5", "--min-precision", " fail =0.5",
                   workdir=tmp_path)
    assert _ok(folded)
    labels = folded.report["all"]["labels"]
    assert {c["label"] for c in folded.checks()} <= set(labels), "check labels use the display spelling"
    write_config(tmp_path, {"labels": {"aliases": {"pass": ["ok", "Pass"], "fail": ["FAIL"]}},
                            "agreement": {"min_recall": {"ok": 0.5}}})
    aliased = agree(path, "--min-precision", "FAIL=0.5", workdir=tmp_path)
    assert _ok(aliased)
    assert {(c["kind"], c["label"]) for c in aliased.checks()} == {("min_recall", "pass"), ("min_precision", "fail")}


def test_case_sensitive_named_label_must_match_exactly(tmp_path):
    path = single(tmp_path / "c.csv", pf_pairs(150, seed=9))
    _exit2(agree(path, "--min-recall", "PASS=0.5", workdir=tmp_path))
    assert agree(path, "--min-recall", " pass =0.5", workdir=tmp_path).code in (0, 1), "outer spaces are stripped"


def test_label_order_entries_are_normalised(tmp_path):
    pairs = [("Bad", "bad"), ("ok", "OK"), ("good", "Good"), ("ok", "good")] * 40
    rep = _ok(agree(single(tmp_path / "o.csv", pairs), "--ignore-case", "--weights", "linear",
                    "--label-order", "BAD,Ok,GOOD", workdir=tmp_path))
    assert rep["all"]["kappa_weighted"]["value"] is not None


COLLISIONS = {
    "case": ("pass", "PASS"),
    "inner-whitespace": ("not ok", "not  ok"),
    "nfkc": ("pass", "ｐａｓｓ"),          # fullwidth
    "number": ("4", "4.0"),
    "zero-width-space": ("pass", "pass​"),
    "word-joiner": ("fail", "fa⁠il"),
}


@pytest.mark.parametrize("name", COLLISIONS)
def test_collisions_warn_and_never_merge(tmp_path, name):
    a, b = COLLISIONS[name]
    base = [(a, a)] * 60 + [("other", "other")] * 60 + [(a, "other")] * 10
    hit = agree(single(tmp_path / "hit.csv", base + [(b, a)] * 8), workdir=tmp_path)
    ctl = agree(single(tmp_path / "ctl.csv", base + [("zzz", a)] * 8), workdir=tmp_path)
    assert b in _ok(hit)["all"]["labels"] and a in hit.report["all"]["labels"], "colliding spellings stay separate"
    assert len(_warnings(hit)) > len(_warnings(_ok(ctl) and ctl)), f"no collision warning for {name}"


def test_inner_whitespace_is_not_touched_even_when_folding(tmp_path):
    pairs = [("not ok", "not ok")] * 50 + [("not  ok", "not ok")] * 5 + [("fine", "fine")] * 50
    rep = _ok(agree(single(tmp_path / "w.csv", pairs), "--ignore-case", workdir=tmp_path))
    assert len(rep["all"]["labels"]) == 3


def test_outer_whitespace_including_nbsp_is_stripped(tmp_path):
    pairs = [("pass", "pass ")] * 50 + [(" fail", "fail ")] * 50
    rep = _ok(agree(single(tmp_path / "s.csv", pairs), workdir=tmp_path))
    assert sorted(rep["all"]["labels"]) == ["fail", "pass"]


@pytest.mark.parametrize("pair", [("4", "4.0"), ("4", "04")])
def test_same_number_two_spellings_with_weights_is_exit2(tmp_path, pair):
    pairs = [(str(i), str(i)) for i in (1, 2, 3, 5)] * 30 + [pair] * 10
    _exit2(agree(single(tmp_path / "n.csv", pairs), "--weights", "linear", workdir=tmp_path))


@pytest.mark.parametrize("label", ["nan", "inf", "-inf", "1e0", "1_0", "١", "+1", "1.", ".5", " 1 2 ", "0x1"])
def test_only_ascii_decimals_count_as_numbers(tmp_path, label):
    """Reply section 6.7: ASCII -?\\d+(\\.\\d+)? only. Anything else makes the scale non-numeric: exit 2
    without a label_order."""
    pairs = [(str(i), str(i)) for i in range(1, 6)] * 30 + [("3", label)] * 3
    _exit2(agree(single(tmp_path / "x.csv", pairs), "--weights", "quadratic", workdir=tmp_path))


@pytest.mark.parametrize("scale", [["-2", "-1", "0", "1", "2"], ["0.5", "1.0", "1.5", "2.5"]])
def test_negative_and_decimal_labels_are_numbers(tmp_path, scale):
    pairs = [(a, a) for a in scale] * 30 + [(scale[0], scale[1])] * 5
    rep = _ok(agree(single(tmp_path / "x.csv", pairs), "--weights", "quadratic", workdir=tmp_path))
    assert rep["all"]["kappa_weighted"]["value"] is not None
