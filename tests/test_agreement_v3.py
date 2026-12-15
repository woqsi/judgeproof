# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""`agreement` in 0.3.0: input shapes, label matching, settings, report v1,
weighted kappa, the extra gates and the regression gate. Eng's unit tests;
QA's contract tests live in tests/test_contract_*.py and tests/stats/."""
import json
import random

import numpy as np
import pytest

from judgeproof.agreement import disagreement_weights, kappa, weighted_kappa
from judgeproof.labels import InputError, LabelMatcher, fingerprint, is_numeric

from .conftest import FIXTURES

SW = FIXTURES / "mtbench_stronger_weaker.csv"
BIN = FIXTURES / "mtbench_binary.csv"


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def run_json(cli, tmp_path, *argv, name="r.json"):
    out = tmp_path / name
    code, stdout, err = cli("agreement", *argv, "--json", out)
    data = json.loads(out.read_text()) if out.exists() else None
    return code, data, stdout, err


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # no stray judgeproof.toml


def scores_csv(tmp_path, n=300, seed=1, raters=3, blank=0.2):
    rng = random.Random(seed)
    wide = ["id," + ",".join(f"a{k}" for k in range(1, raters + 1)) + ",judge"]
    long = ["id,rater,human,judge"]
    for i in range(n):
        t = rng.randint(1, 5)
        hs = [str(min(5, max(1, t + rng.choice([-1, 0, 0, 0, 1])))) for _ in range(raters)]
        if rng.random() < blank:
            hs[-1] = ""
        j = str(min(5, max(1, t + rng.choice([-1, 0, 0, 1]))))
        wide.append(f"i{i}," + ",".join(hs) + f",{j}")
        long += [f"i{i},a{k + 1},{h},{j}" for k, h in enumerate(hs) if h]
    return write(tmp_path / "wide.csv", "\n".join(wide) + "\n"), write(tmp_path / "long.csv", "\n".join(long) + "\n")


# --- statistics -------------------------------------------------------------

def test_weighted_kappa_matches_sklearn_on_random_tables():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(300):
        k = int(rng.integers(2, 7))
        n = int(rng.integers(5, 200))
        h, j = rng.integers(0, k, n), rng.integers(0, k, n)
        if rng.random() < 0.5:
            j = np.where(rng.random(n) < 0.7, h, j)
        cm = np.zeros((k, k))
        np.add.at(cm, (h, j), 1)
        for weights in ("linear", "quadratic"):
            ours = weighted_kappa(cm, disagreement_weights(range(k), weights))
            ref = sk.cohen_kappa_score(h, j, labels=list(range(k)), weights=weights)
            if np.isnan(ref):
                assert np.isnan(ours)
            else:
                assert ours == pytest.approx(ref, abs=1e-9)
        assert kappa(cm) == pytest.approx(sk.cohen_kappa_score(h, j, labels=list(range(k))), abs=1e-9, nan_ok=True)


def test_two_labels_weighted_equals_unweighted():
    cm = np.array([[40, 10], [5, 45]])
    for w in ("linear", "quadratic"):
        assert weighted_kappa(cm, disagreement_weights([0, 1], w)) == pytest.approx(kappa(cm))


def test_numeric_positions_are_values_not_ranks():
    sk = pytest.importorskip("sklearn.metrics")
    h = [1, 2, 3, 5, 5, 3, 2, 1, 5, 3]
    j = [1, 3, 3, 5, 3, 5, 2, 2, 5, 1]
    labs = [1, 2, 3, 5]
    cm = np.zeros((4, 4))
    for a, b in zip(h, j):
        cm[labs.index(a), labs.index(b)] += 1
    ours = weighted_kappa(cm, disagreement_weights(labs, "linear"))
    assert ours == pytest.approx(sk.cohen_kappa_score(h, j, labels=[1, 2, 3, 4, 5], weights="linear"), abs=1e-9)
    assert ours != pytest.approx(sk.cohen_kappa_score(h, j, labels=labs, weights="linear"), abs=1e-6)


def test_weighted_kappa_undefined_is_nan():
    assert np.isnan(weighted_kappa([[5, 0], [0, 0]], disagreement_weights([0, 1], "linear")))
    assert np.isnan(weighted_kappa([[5]], disagreement_weights([0], "quadratic")))


@pytest.mark.parametrize("label,ok", [("4", True), ("-2", True), ("4.0", True), ("1e0", False), ("nan", False),
                                      ("inf", False), ("1_0", False), ("١", False), ("4.", False), (" 4", False)])
def test_numeric_means_ascii_decimal(label, ok):
    assert is_numeric(label) is ok


# --- input shapes ------------------------------------------------------------

def test_wide_and_long_give_the_same_numbers(cli, tmp_path):
    wide, long = scores_csv(tmp_path)
    cols = ["--human-col", "a1", "--human-col", "a2", "--human-col", "a3"]
    c1, a, _, _ = run_json(cli, tmp_path, wide, *cols, "--weights", "quadratic", name="w.json")
    c2, b, _, _ = run_json(cli, tmp_path, long, "--rater-col", "rater", "--weights", "quadratic", name="l.json")
    assert c1 == c2 == 0
    assert a["dataset"]["format"] == "wide" and b["dataset"]["format"] == "long"
    for key in ("agreement", "kappa", "kappa_weighted", "per_label", "confusion_rows_human_cols_judge"):
        assert a["all"][key] == b["all"][key]
    assert a["dataset"]["fingerprint"] == b["dataset"]["fingerprint"]
    assert a["dataset"]["n_items"] == 300 and a["all"]["n_rows"] == a["dataset"]["n_human_labels"]


def test_single_format_and_skips(cli, tmp_path):
    f = write(tmp_path / "s.csv", "id,human,judge\n1,a,a\n2,,b\n3,b,\n4,b,b\n")
    code, d, out, _ = run_json(cli, tmp_path, f)
    assert code == 0 and d["dataset"]["format"] == "single"
    assert d["dataset"]["skipped"] == {"no_judge_label": 1, "no_human_label": 1}
    assert "skipped 2 row(s) with an empty human or judge label" in out


def test_long_without_rater_warns_and_duplicate_rater_rows_exit_2(cli, tmp_path):
    f = write(tmp_path / "l.csv", "id,rater,human,judge\n1,x,a,a\n1,y,a,a\n2,x,b,b\n")
    code, d, _, _ = run_json(cli, tmp_path, f)
    assert code == 0 and any("pass --rater-col" in w for w in d["all"]["warnings"])
    write(f, "id,rater,human,judge\n1,x,a,a\n1,x,a,a\n2,x,b,b\n")
    code, _, err = cli("agreement", f, "--rater-col", "rater")
    assert code == 2 and "two rows for rater 'x'" in err


def test_wide_with_repeated_ids_exit_2(cli, tmp_path):
    f = write(tmp_path / "w.csv", "id,a,b,judge\n1,x,x,x\n1,y,y,y\n")
    code, _, err = cli("agreement", f, "--human-col", "a", "--human-col", "b")
    assert code == 2 and "repeat" in err


def test_judge_conflict_warns(cli, tmp_path):
    f = write(tmp_path / "c.csv", "id,human,judge\n1,a,a\n1,a,b\n2,b,b\n")
    code, d, _, _ = run_json(cli, tmp_path, f)
    assert code == 0 and any("different judge labels" in w for w in d["all"]["warnings"])


def test_utf8_bom_header(cli, tmp_path):
    f = tmp_path / "bom.csv"
    f.write_bytes("id,human,judge\n1,a,a\n2,b,b\n".encode("utf-8-sig"))
    assert cli("agreement", f)[0] == 0


def test_items_warning_when_pairs_hide_a_small_n(cli, tmp_path):
    wide, _ = scores_csv(tmp_path, n=40, blank=0)
    code, d, _, _ = run_json(cli, tmp_path, wide, "--human-col", "a1", "--human-col", "a2", "--human-col", "a3")
    assert any("only 40 labeled items (120 human labels)" in w for w in d["all"]["warnings"])


# --- label matching ----------------------------------------------------------

def messy(tmp_path):
    return write(tmp_path / "m.csv", "id,human,judge\n" + "".join(
        f"m{i},{['Pass', 'pass ', 'PASS', 'fail', 'Fail'][i % 5]},{['pass', 'fail'][i % 3 == 0]}\n" for i in range(120)))


def test_case_collisions_warn_but_dont_merge(cli, tmp_path):
    code, d, _, _ = run_json(cli, tmp_path, messy(tmp_path))
    assert code == 0 and len(d["all"]["labels"]) == 5
    assert any("differ only by case" in w for w in d["all"]["warnings"])


def test_ignore_case_and_aliases_merge(cli, tmp_path):
    f = messy(tmp_path)
    _, d, _, _ = run_json(cli, tmp_path, f, "--ignore-case")
    assert sorted(lab.casefold() for lab in d["all"]["labels"]) == ["fail", "pass"]
    write(tmp_path / "judgeproof.toml", '[labels]\naliases = {pass = ["Pass", "PASS"], fail = ["Fail"]}\n')
    _, d2, _, _ = run_json(cli, tmp_path, f)
    assert sorted(d2["all"]["labels"]) == ["fail", "pass"]
    assert d2["all"]["kappa"] == d["all"]["kappa"]


def test_display_spelling_comes_from_human_labels(cli, tmp_path):
    f = write(tmp_path / "d.csv", "id,human,judge\n" + "".join(f"{i},Pass,PASS\n" for i in range(3)) + "9,fail,fail\n")
    _, d, _, _ = run_json(cli, tmp_path, f, "--ignore-case")
    assert "Pass" in d["all"]["labels"]


@pytest.mark.parametrize("aliases,message", [
    ('{pass = ["ok"], good = ["ok"]}', "listed under both"),
    ('{pass = ["good"], good = ["fine"]}', "itself a canonical"),
    ('{pass = [""]}', "empty spelling"),
])
def test_alias_errors_exit_2(cli, tmp_path, aliases, message):
    write(tmp_path / "judgeproof.toml", f"[labels]\naliases = {aliases}\n")
    code, _, err = cli("agreement", BIN)
    assert code == 2 and message in err


def test_alias_keys_that_fold_together_exit_2():
    with pytest.raises(InputError, match="once case is ignored"):
        LabelMatcher(case_sensitive=False, aliases={"Pass": ["ok"], "pass": ["fine"]})


def test_missing_values_and_missing_like_warning(cli, tmp_path):
    f = write(tmp_path / "n.csv", "id,human,judge\n1,a,a\n2,N/A,b\n3,b,b\n")
    _, d, _, _ = run_json(cli, tmp_path, f)
    assert "N/A" in d["all"]["labels"] and any("missing-value marker" in w for w in d["all"]["warnings"])
    write(tmp_path / "judgeproof.toml", '[labels]\nmissing_values = ["n/a"]\ncase_sensitive = false\n')
    _, d, _, _ = run_json(cli, tmp_path, f)
    assert "N/A" not in d["all"]["labels"] and d["dataset"]["skipped"]["no_human_label"] == 1


def test_lookalike_warnings(cli, tmp_path):
    f = write(tmp_path / "z.csv", "id,human,judge\n1,4,4.0\n2,pass​,pass\n3,a  b,a b\n")
    _, d, _, _ = run_json(cli, tmp_path, f)
    w = " | ".join(d["all"]["warnings"])
    assert "same number" in w and "invisible character (U+200B)" in w and "spaces inside the label" in w


def test_fingerprint_is_unambiguous():
    assert fingerprint({"1": ["a|b"]}) != fingerprint({"1": ["a", "b"]})
    assert fingerprint({"1": ["b", "a"], "2": ["c"]}) == fingerprint({"2": ["c"], "1": ["a", "b"]})


# --- settings ----------------------------------------------------------------

def test_settings_file_gates_and_flag_override(cli, tmp_path):
    write(tmp_path / "judgeproof.toml", "[agreement]\nmin_kappa = 0.6\nmin_recall = {weaker = 0.8}\n")
    code, d, out, _ = run_json(cli, tmp_path, SW)
    assert code == 1 and {c["kind"] for c in d["gate"]["checks"]} == {"min_kappa", "min_recall"}
    assert "kappa CI lower bound 0.266 is below --min-kappa 0.6" in out
    code, d, _, _ = run_json(cli, tmp_path, SW, "--min-kappa", "0.1", "--min-recall", "weaker=0.2")
    assert code == 0 and d["settings"]["min_recall"] == {"weaker": 0.2}


def test_min_recall_merges_by_label(cli, tmp_path):
    write(tmp_path / "judgeproof.toml", "[agreement]\nmin_recall = {weaker = 0.8, stronger = 0.5}\n")
    _, d, _, _ = run_json(cli, tmp_path, SW, "--min-recall", "weaker=0.1")
    assert d["settings"]["min_recall"] == {"weaker": 0.1, "stronger": 0.5}


def test_pyproject_table(cli, tmp_path):
    write(tmp_path / "pyproject.toml", '[tool.judgeproof.agreement]\nmin_kappa = 0.9\n')
    assert cli("agreement", BIN)[0] == 1


@pytest.mark.parametrize("body,message", [
    ("[agreement]\nmin_kapa = 0.6\n", "did you mean 'min_kappa'"),
    ("[agrement]\nmin_kappa = 0.6\n", "did you mean [agreement]"),
    ("[agreement]\npreset = 'strict'\n", "presets apply to `input check` only"),
    ("[agreement]\nreps = true\n", "whole number"),
    ("[agreement]\nconfidence = 95\n", "write 0.95"),
    ("[agreement]\nseed = -1\n", "whole number, 0 or more"),
    ("[agreement]\nmin_recall = {weaker = 80}\n", "between 0 and 1"),
    ("[labels]\nhuman_cols = []\n", "non-empty list"),
])
def test_bad_settings_exit_2(cli, tmp_path, body, message):
    write(tmp_path / "judgeproof.toml", body)
    code, _, err = cli("agreement", BIN)
    assert code == 2 and message in err


def test_a_typo_in_another_commands_table_doesnt_break_input_check(tmp_path):
    from judgeproof.settings import SettingsError, resolve
    write(tmp_path / "judgeproof.toml", "[agreement]\nmin_kapa = 1\n[input]\npreset = 'strict'\n")
    assert resolve(cwd=tmp_path).preset == "strict"
    write(tmp_path / "judgeproof.toml", "[agrement]\n")
    with pytest.raises(SettingsError, match="unknown table"):
        resolve(cwd=tmp_path)


@pytest.mark.parametrize("argv,message", [
    (["--min-recall", "weaker=abc"], "not a number"),
    (["--min-recall", "weaker=80"], "between 0 and 1"),
    (["--min-recall", "nope=0.5"], "not in the data"),
    (["--min-precision", "=0.5"], "LABEL=VALUE"),
    (["--min-kappa", "5"], "between -1 and 1"),
    (["--min-kappa", "nan"], "must be a number"),
    (["--seed", "-1"], "0 or more"),
    (["--reps", "300"], "use at least 400 reps"),
    (["--confidence", "0.99", "--reps", "1000"], "use at least 2000 reps"),
    (["--confidence", "1"], "between 0.5 and 1"),
])
def test_bad_flags_exit_2(cli, argv, message):
    code, _, err = cli("agreement", SW, *argv)
    assert code == 2 and message in err


def test_ignore_case_can_be_turned_off_by_flag(cli, tmp_path):
    f = messy(tmp_path)
    write(tmp_path / "judgeproof.toml", "[labels]\ncase_sensitive = false\n")
    _, d, _, _ = run_json(cli, tmp_path, f, "--no-ignore-case")
    assert len(d["all"]["labels"]) == 5 and d["settings"]["case_sensitive"] is True


def test_named_labels_are_normalised(cli, tmp_path):
    f = messy(tmp_path)
    code, d, _, _ = run_json(cli, tmp_path, f, "--ignore-case", "--min-recall", " pass =0.1")
    assert code == 0 and list(d["settings"]["min_recall"]) == ["PASS"]


def test_low_reps_warns(cli, tmp_path):
    _, d, _, _ = run_json(cli, tmp_path, SW, "--reps", "1000")
    assert any("25 resamples in each tail" in w for w in d["all"]["warnings"])


# --- report v1 ---------------------------------------------------------------

def schema():
    import importlib.resources
    return json.loads(importlib.resources.files("judgeproof").joinpath("agreement.schema.json").read_text())


def test_report_v1_shape_and_schema(cli, tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    wide, _ = scores_csv(tmp_path)
    for argv in ([SW], [SW, "--group", "category", "--min-kappa", "0.3"],
                 [wide, "--human-col", "a1", "--human-col", "a2", "--weights", "linear", "--min-weighted-kappa", "0.5",
                  "--min-precision", "3=0.2", "--min-items", "10", "--gate-basis", "lower", "--confidence", "0.9"]):
        _, d, _, _ = run_json(cli, tmp_path, *argv)
        jsonschema.validate(d, schema())
        assert d["schema_version"] == "1" and d["tool"] == "judgeproof agreement"


def test_ci_at_confidence_and_ci95_unchanged(cli, tmp_path):
    _, a, _, _ = run_json(cli, tmp_path, SW, name="a.json")
    _, b, _, _ = run_json(cli, tmp_path, SW, "--confidence", "0.99", "--reps", "4000", name="b.json")
    _, c, _, _ = run_json(cli, tmp_path, SW, "--confidence", "0.99", name="c.json")
    assert a["all"]["kappa"]["ci"] == a["all"]["kappa"]["ci95"]
    assert c["all"]["kappa"]["ci95"] == a["all"]["kappa"]["ci95"]
    lo99, hi99 = c["all"]["kappa"]["ci"]
    assert lo99 < a["all"]["kappa"]["ci95"][0] and hi99 > a["all"]["kappa"]["ci95"][1]
    assert b["all"]["kappa"]["ci95"] != a["all"]["kappa"]["ci95"]   # more reps, a different draw


@pytest.mark.parametrize("extra", [["--weights", "linear", "--label-order", "stronger,weaker"], ["--confidence", "0.9"],
                                   ["--human-col", "human"], ["--min-precision", "weaker=0.1"]])
def test_ci95_bit_identical_with_non_gating_flags(cli, tmp_path, extra):
    _, a, _, _ = run_json(cli, tmp_path, SW, name="a.json")
    _, b, _, _ = run_json(cli, tmp_path, SW, *extra, name="b.json")
    assert a["all"]["kappa"]["ci95"] == b["all"]["kappa"]["ci95"]
    assert a["all"]["agreement"]["ci95"] == b["all"]["agreement"]["ci95"]


def test_mtbench_numbers_locked(cli, tmp_path):
    _, d, _, _ = run_json(cli, tmp_path, SW)
    assert d["all"]["agreement"]["value"] == pytest.approx(0.874, abs=5e-4)
    assert d["all"]["kappa"]["value"] == pytest.approx(0.352, abs=5e-4)
    assert [round(x, 3) for x in d["all"]["kappa"]["ci95"]] == [0.266, 0.437]
    assert d["all"]["per_label"]["weaker"]["recall"] == pytest.approx(43 / 148)


def test_same_seed_byte_identical_json(cli, tmp_path):
    run_json(cli, tmp_path, SW, "--seed", "3", name="a.json")
    run_json(cli, tmp_path, SW, "--seed", "3", name="b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    run_json(cli, tmp_path, SW, "--seed", "4", name="c.json")
    assert (tmp_path / "a.json").read_bytes() != (tmp_path / "c.json").read_bytes()


def test_undefined_numbers_are_null_and_gate_fails(cli, tmp_path):
    f = write(tmp_path / "one.csv", "id,human,judge\n1,a,a\n2,a,a\n")
    code, d, _, _ = run_json(cli, tmp_path, f, "--min-kappa", "0.1")
    assert code == 1
    assert d["all"]["kappa"]["value"] is None and d["all"]["kappa"]["ci95"] == [None, None]
    assert "NaN" not in (tmp_path / "r.json").read_text()


def test_groups_live_under_groups_and_reserved_names_only_there(cli, tmp_path):
    f = write(tmp_path / "g.csv", "id,human,judge,cat\n" + "".join(
        f"{i},{['a', 'b'][i % 2]},{['a', 'b'][i % 3 == 0]},{['tool', 'all', 'x'][i % 3]}\n" for i in range(60)))
    code, d, out, _ = run_json(cli, tmp_path, f, "--group", "cat")
    assert code == 0
    assert set(d["groups"]) == {"tool", "all", "x"} and "x" in d and d["all"]["n_rows"] == 60
    assert d["tool"] == "judgeproof agreement"
    assert any("group 'tool' is only under `groups`" in w for w in d["all"]["warnings"])


# --- weights -----------------------------------------------------------------

def test_weights_need_an_order(cli, tmp_path):
    code, _, err = cli("agreement", SW, "--weights", "linear")
    assert code == 2 and "set label_order" in err
    code, _, err = cli("agreement", SW, "--min-weighted-kappa", "0.5")
    assert code == 2 and "--weights" in err
    code, _, err = cli("agreement", SW, "--weights", "linear", "--label-order", "stronger")
    assert code == 2 and "at least two" in err
    code, _, err = cli("agreement", SW, "--weights", "linear", "--label-order", "stronger,weaker,stronger")
    assert code == 2 and "twice" in err


def test_label_not_in_order_names_the_column(cli, tmp_path):
    f = write(tmp_path / "e.csv", "id,human,judge\n1,1,1\n2,2,ERROR\n3,3,3\n")
    code, _, err = cli("agreement", f, "--weights", "linear", "--label-order", "1,2,3")
    assert code == 2 and "judge column: 'ERROR' on 1 item(s)" in err


def test_same_number_twice_with_weights_exit_2(cli, tmp_path):
    f = write(tmp_path / "t.csv", "id,human,judge\n1,4,4.0\n2,3,3\n")
    assert cli("agreement", f)[0] == 0
    code, _, err = cli("agreement", f, "--weights", "quadratic")
    assert code == 2 and "same number" in err


def test_one_to_five_weighted_gate(cli, tmp_path):
    wide, _ = scores_csv(tmp_path, raters=1, blank=0)
    code, d, out, _ = run_json(cli, tmp_path, wide, "--human-col", "a1", "--weights", "quadratic",
                               "--label-order", "1,2,3,4,5", "--min-weighted-kappa", "0.7")
    assert "weighted kappa (quadratic):" in out and "Cohen's kappa:" in out
    lo = d["all"]["kappa_weighted"]["ci"][0]
    assert code == (1 if lo < 0.7 else 0)
    code2, _, _, _ = run_json(cli, tmp_path, wide, "--human-col", "a1", "--weights", "quadratic",
                              "--label-order", "1,2,3,4,5", "--min-weighted-kappa", f"{lo + 0.01:.4f}")
    assert code2 == 1


def test_unused_declared_label_counts(cli, tmp_path):
    f = write(tmp_path / "u.csv", "id,human,judge\n1,1,1\n2,2,3\n3,3,3\n4,1,3\n5,3,1\n")
    _, a, _, _ = run_json(cli, tmp_path, f, "--weights", "linear", "--label-order", "1,2,3", name="a.json")
    _, b, _, _ = run_json(cli, tmp_path, f, "--weights", "linear", "--label-order", "1,2,3,4", name="b.json")
    _, c, _, _ = run_json(cli, tmp_path, f, "--weights", "linear", "--label-order", "1,2,2.5,3", name="c.json")
    assert a["all"]["kappa_weighted"]["value"] == pytest.approx(b["all"]["kappa_weighted"]["value"])   # end label
    assert a["all"]["kappa_weighted"]["value"] != pytest.approx(c["all"]["kappa_weighted"]["value"])   # middle label
    assert b["all"]["confusion_rows_human_cols_judge"][3] == [0, 0, 0, 0]


# --- other gates -------------------------------------------------------------

def test_min_precision_min_items_and_gate_basis(cli, tmp_path):
    code, d, out, _ = run_json(cli, tmp_path, SW, "--min-precision", "weaker=0.9")
    p = d["all"]["per_label"]["weaker"]["precision"]
    assert code == (1 if p < 0.9 else 0) and "precision on 'weaker'" in out
    code, out, _ = cli("agreement", SW, "--min-items", "985")
    assert code == 1 and "only 984 items analysed, below --min-items 985" in out
    assert cli("agreement", SW, "--min-items", "984")[0] == 0
    rec = 43 / 148
    assert cli("agreement", SW, "--min-recall", f"weaker={rec - 0.01:.4f}")[0] == 0
    code, d, out, _ = run_json(cli, tmp_path, SW, "--min-recall", f"weaker={rec - 0.01:.4f}", "--gate-basis", "lower")
    assert code == 1 and "recall CI lower bound on 'weaker'" in out
    chk = d["gate"]["checks"][0]
    assert chk["basis"] == "lower" and chk["confidence"] == 0.95


def test_internal_errors_exit_2(cli, monkeypatch):
    import judgeproof.agreement as ag

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(ag, "report", boom)
    code, _, err = cli("agreement", SW)
    assert code == 2 and "internal error" in err


# --- regression gate ----------------------------------------------------------

def edited(tmp_path, name, fn):
    import csv
    with open(SW, newline="") as f:
        rows = list(csv.DictReader(f))
    fn(rows)
    path = tmp_path / name
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture
def base(cli, tmp_path):
    run_json(cli, tmp_path, SW, name="base.json")
    return tmp_path / "base.json"


def test_baseline_needs_a_margin(cli, base):
    code, _, err = cli("agreement", SW, "--baseline", base)
    assert code == 2 and "needs a margin" in err


def test_baseline_same_data_passes(cli, tmp_path, base):
    code, d, _, _ = run_json(cli, tmp_path, SW, "--baseline", base, "--max-kappa-drop", "0.05", "--max-recall-drop", "0.1")
    assert code == 0 and d["baseline"]["fingerprint_match"] and d["baseline"]["kappa_drop"] == 0
    assert {c["kind"] for c in d["gate"]["checks"]} == {"baseline_items", "baseline_kappa", "baseline_recall"}


def test_baseline_worse_judge_fails(cli, tmp_path, base):
    def worse(rows):
        n = 0
        for r in rows:
            if r["human"] == r["judge"] == "weaker" and n < 20:
                r["judge"], n = "stronger", n + 1
    f = edited(tmp_path, "worse.csv", worse)
    code, out, _ = cli("agreement", f, "--baseline", base, "--max-kappa-drop", "0.05", "--max-recall-drop", "0.1")
    assert code == 1 and "kappa dropped by" in out and "recall on 'weaker' dropped by" in out


def test_baseline_items_catches_a_judge_that_goes_blank(cli, tmp_path, base):
    def blank(rows):
        n = 0
        for r in rows:
            if r["human"] != r["judge"] and n < 40:
                r["judge"], n = "", n + 1
    f = edited(tmp_path, "blank.csv", blank)
    code, d, out, _ = run_json(cli, tmp_path, f, "--baseline", base, "--max-kappa-drop", "0.05")
    assert d["all"]["kappa"]["value"] > 0.352          # the judge looks better...
    assert code == 1 and "40 judge-vs-human pair(s) the baseline analysed have no judge label now" in out
    assert "40 fewer judge-vs-human pairs than the baseline (984 -> 944)" in out
    assert len(d["dataset"]["judge_blank"]) == 40 and d["dataset"]["judge_blank"][0][1] == "human"


def test_baseline_other_humans_exit_2_unless_any(cli, tmp_path, base):
    def other(rows):
        rows[0]["human"] = "weaker" if rows[0]["human"] == "stronger" else "stronger"
    f = edited(tmp_path, "other.csv", other)
    code, _, err = cli("agreement", f, "--baseline", base, "--max-kappa-drop", "0.05")
    assert code == 2 and "different human labels" in err
    code, d, out, _ = run_json(cli, tmp_path, f, "--baseline", base, "--max-kappa-drop", "0.05", "--baseline-data", "any")
    assert d["baseline"]["fingerprint_match"] is False and "different human labels" in out
    items = [c for c in d["gate"]["checks"] if c["kind"] == "baseline_items"]
    assert len(items) == 2 and all(c["passed"] for c in items)      # runs under `any` too


def test_baseline_fingerprint_ignores_row_order_and_judge(cli, tmp_path, base):
    f = edited(tmp_path, "rev.csv", lambda rows: rows.reverse())
    assert cli("agreement", f, "--baseline", base, "--max-kappa-drop", "0.05")[0] == 0


def test_baseline_label_settings_must_match(cli, tmp_path, base):
    write(tmp_path / "judgeproof.toml", '[labels]\naliases = {stronger = ["unsure"]}\n')
    code, _, err = cli("agreement", SW, "--baseline", base, "--max-kappa-drop", "0.05")
    assert code == 2 and "aliases" in err


def test_baseline_weights_must_match_both_ways(cli, tmp_path, base):
    code, _, err = cli("agreement", SW, "--baseline", base, "--max-kappa-drop", "0.05",
                       "--weights", "linear", "--label-order", "stronger,weaker")
    assert code == 2 and "weights" in err
    run_json(cli, tmp_path, SW, "--weights", "linear", "--label-order", "stronger,weaker", name="wbase.json")
    code, _, err = cli("agreement", SW, "--baseline", tmp_path / "wbase.json", "--max-kappa-drop", "0.05")
    assert code == 2 and "weights" in err
    code, d, _, _ = run_json(cli, tmp_path, SW, "--baseline", tmp_path / "wbase.json", "--max-kappa-drop", "0.05",
                             "--weights", "linear", "--label-order", "stronger,weaker")
    assert code == 0 and d["baseline"]["kappa_weighted_drop"] == 0


def test_baseline_versions(cli, tmp_path, base):
    d = json.loads(base.read_text())
    legacy = {k: v for k, v in d.items() if k in ("all", "gate")}
    write(tmp_path / "legacy.json", json.dumps(legacy))
    code, _, err = cli("agreement", SW, "--baseline", tmp_path / "legacy.json", "--max-kappa-drop", "0.05")
    assert code == 2 and "0.2.0" in err
    code, _, _ = cli("agreement", SW, "--baseline", tmp_path / "legacy.json", "--max-kappa-drop", "0.05",
                     "--baseline-data", "any")
    assert code == 0
    write(tmp_path / "new.json", json.dumps(dict(d, schema_version="2")))
    code, _, err = cli("agreement", SW, "--baseline", tmp_path / "new.json", "--max-kappa-drop", "0.05")
    assert code == 2 and "regenerate it with this version" in err
    write(tmp_path / "input.json", json.dumps({"schema_version": "1", "tool": "judgeproof input check"}))
    code, _, err = cli("agreement", SW, "--baseline", tmp_path / "input.json", "--max-kappa-drop", "0.05")
    assert code == 2 and "not an `agreement --json` report" in err
    code, _, err = cli("agreement", SW, "--baseline", tmp_path / "nope.json", "--max-kappa-drop", "0.05")
    assert code == 2 and "not found" in err


def test_baseline_margin_edge(cli, tmp_path):
    # 0.80 -> 0.70 against a 0.10 margin must pass (0.8 - 0.7 = 0.10000000000000009).
    rows = "id,human,judge\n" + "".join(f"a{i},a,{'b' if i < 3 else 'a'}\n" for i in range(10))
    rows += "".join(f"b{i},b,b\n" for i in range(10))
    f = write(tmp_path / "e.csv", rows)
    run_json(cli, tmp_path, f, name="b.json")
    d = json.loads((tmp_path / "b.json").read_text())
    assert d["all"]["per_label"]["a"]["recall"] == pytest.approx(0.7)
    d["all"]["per_label"]["a"]["recall"] = 0.8
    write(tmp_path / "b.json", json.dumps(d))
    assert cli("agreement", f, "--baseline", tmp_path / "b.json", "--max-recall-drop", "0.1")[0] == 0
    assert cli("agreement", f, "--baseline", tmp_path / "b.json", "--max-recall-drop", "0.0999")[0] == 1


def test_baseline_label_missing_now_fails_closed(cli, tmp_path, base):
    d = json.loads(base.read_text())
    d["all"]["per_label"]["gone"] = {"human_count": 50, "judge_count": 50, "recall": 0.9, "precision": 0.9}
    write(tmp_path / "b2.json", json.dumps(d))
    code, out, _ = cli("agreement", SW, "--baseline", tmp_path / "b2.json", "--max-recall-drop", "0.1")
    assert code == 1 and "label 'gone'" in out


def test_baseline_warns_about_noise_on_small_sets(cli, tmp_path):
    rows = "".join(f"{i},{'ab'[i % 2]},{'ab'[i % 3 == 0]}\n" for i in range(150))
    f = write(tmp_path / "s.csv", "id,human,judge\n" + rows)
    run_json(cli, tmp_path, f, name="b.json")
    _, d, out, _ = run_json(cli, tmp_path, f, "--baseline", tmp_path / "b.json", "--max-kappa-drop", "0.05")
    assert any("only 150 items: run-to-run noise" in w for w in d["baseline"]["warnings"]) and "temperature 0" in out


# --- human baseline (alpha) ----------------------------------------------------

def _linear(v1, v2, i1, i2, n_v, dtype=np.float64):
    return np.abs(v1 - v2).astype(dtype)


def test_alpha_matches_the_krippendorff_package():
    kr = pytest.importorskip("krippendorff")
    from judgeproof.alpha import alpha, distances, unit
    rng = np.random.default_rng(0)
    for _ in range(300):
        k, raters, n = int(rng.integers(2, 6)), int(rng.integers(2, 5)), int(rng.integers(3, 60))
        data = rng.integers(0, k, (raters, n)).astype(float)
        data[rng.random((raters, n)) < 0.3] = np.nan
        o = sum(unit(data[~np.isnan(data[:, u]), u].astype(int), k) for u in range(n))
        for weights, level in (("none", "nominal"), ("quadratic", "interval"), ("linear", _linear)):
            ours = alpha(o, distances(k, weights, range(k)))
            with np.errstate(all="ignore"):
                ref = kr.alpha(reliability_data=data, level_of_measurement=level, value_domain=list(range(k)))
            assert ours == pytest.approx(ref, abs=1e-9, nan_ok=True)


def test_judge_human_units_match_the_package():
    kr = pytest.importorskip("krippendorff")
    from judgeproof.alpha import alpha, distances, item_matrices
    rng = np.random.default_rng(1)
    for _ in range(100):
        k, n = int(rng.integers(2, 5)), int(rng.integers(5, 50))
        humans = [rng.integers(0, k, int(rng.integers(2, 4))) for _ in range(n)]
        judges = [int(rng.integers(0, k)) for _ in range(n)]
        _, jh = item_matrices(humans, judges, k)
        pairs = np.array([[j, h] for hs, j in zip(humans, judges) for h in hs], dtype=float).T
        for weights, level in (("none", "nominal"), ("quadratic", "interval")):
            with np.errstate(all="ignore"):
                ref = kr.alpha(reliability_data=pairs, level_of_measurement=level, value_domain=list(range(k)))
            assert alpha(jh.sum(0), distances(k, weights, range(k))) == pytest.approx(ref, abs=1e-9, nan_ok=True)


def test_baseline_wide_equals_long_and_single_has_none(cli, tmp_path):
    wide, long = scores_csv(tmp_path)
    cols = ["--human-col", "a1", "--human-col", "a2", "--human-col", "a3"]
    _, a, out, _ = run_json(cli, tmp_path, wide, *cols, "--within-humans", "0.1", name="w.json")
    _, b, _, _ = run_json(cli, tmp_path, long, "--rater-col", "rater", "--within-humans", "0.1", name="l.json")
    assert a["all"]["human_baseline"] == b["all"]["human_baseline"]
    hb = a["all"]["human_baseline"]
    assert hb["n_items_overlap"] == 300 and hb["metric"] == "nominal"
    assert hb["alpha_difference"]["value"] == pytest.approx(
        hb["alpha_judge_human"]["value"] - hb["alpha_human_human"]["value"])
    assert "human baseline (300 items with 2+ human labels, nominal alpha)" in out
    _, c, _, _ = run_json(cli, tmp_path, SW, name="s.json")
    assert c["all"]["human_baseline"] is None


def test_within_humans_gate(cli, tmp_path):
    wide, _ = scores_csv(tmp_path)
    cols = ["--human-col", "a1", "--human-col", "a2", "--human-col", "a3"]
    _, d, _, _ = run_json(cli, tmp_path, wide, *cols, "--within-humans", "0.1")
    lo = d["all"]["human_baseline"]["alpha_difference"]["ci"][0]
    chk = [c for c in d["gate"]["checks"] if c["kind"] == "within_humans"][0]
    assert chk["value"] == lo and chk["passed"] == (lo >= -0.1)
    tight = f"{-lo - 0.005:.4f}"
    code, out, _ = cli("agreement", wide, *cols, "--within-humans", tight)
    assert code == 1 and "judge-human minus human-human alpha: CI lower bound" in out
    assert cli("agreement", wide, *cols, "--within-humans", f"{-lo + 0.005:.4f}")[0] == 0


def test_within_humans_needs_100_overlap_items(cli, tmp_path):
    wide, _ = scores_csv(tmp_path, n=99, blank=0)
    code, out, _ = cli("agreement", wide, "--human-col", "a1", "--human-col", "a2", "--within-humans", "1")
    assert code == 1 and "too few double-labeled items: 99; need 100" in out


@pytest.mark.parametrize("text,argv,message", [
    ("id,human,judge\n1,a,a\n2,b,b\n", [], "none have"),
    ("id,human,judge\n1,a,a\n1,b,a\n2,b,b\n", [], "pass --rater-col"),
    ("id,rater,human,judge\n1,x,a,a\n1,y,b,b\n2,x,b,b\n", ["--rater-col", "rater"], "one judge label per item"),
])
def test_within_humans_exit_2(cli, tmp_path, text, argv, message):
    f = write(tmp_path / "x.csv", text)
    code, _, err = cli("agreement", f, *argv, "--within-humans", "0.1")
    assert code == 2 and message in err


def test_long_without_rater_has_no_baseline(cli, tmp_path):
    _, long = scores_csv(tmp_path)
    _, d, _, _ = run_json(cli, tmp_path, long)
    assert d["all"]["human_baseline"] is None and any("no human baseline" in w for w in d["all"]["warnings"])


def test_undefined_resamples_make_the_interval_null(cli, tmp_path):
    # 100 items, one rare "b" label: many resamples have no "b" among the overlap items -> alpha undefined.
    rows = ["id,a1,a2,judge"] + [f"{i},a,a,a" for i in range(99)] + ["99,b,b,b"]
    f = write(tmp_path / "r.csv", "\n".join(rows) + "\n")
    code, d, out, _ = run_json(cli, tmp_path, f, "--human-col", "a1", "--human-col", "a2", "--within-humans", "0.5")
    hb = d["all"]["human_baseline"]
    assert hb["alpha_difference"]["value"] == 0 and hb["alpha_difference"]["ci95"] == [None, None]
    assert code == 1 and "undefined" in out


def test_baseline_reuses_the_kappa_draws(cli, tmp_path):
    wide, _ = scores_csv(tmp_path)
    cols = ["--human-col", "a1", "--human-col", "a2", "--human-col", "a3"]
    _, a, _, _ = run_json(cli, tmp_path, wide, *cols, name="a.json")
    _, b, _, _ = run_json(cli, tmp_path, wide, *cols, "--within-humans", "0.1", name="b.json")
    assert a["all"]["kappa"]["ci95"] == b["all"]["kappa"]["ci95"]
    assert a["all"]["human_baseline"] == b["all"]["human_baseline"]


def test_non_random_overlap_warns(cli, tmp_path):
    rng = random.Random(3)
    rows = ["id,a1,a2,judge"]
    for i in range(400):
        h = rng.choice("ab")
        j = h if rng.random() < 0.85 else ("b" if h == "a" else "a")
        second = h if j != h else ""          # adjudication queue: only disagreements get a second label
        rows.append(f"{i},{h},{second},{j}")
    f = write(tmp_path / "q.csv", "\n".join(rows) + "\n")
    _, d, _, _ = run_json(cli, tmp_path, f, "--human-col", "a1", "--human-col", "a2")
    assert any("may not be a random sample" in w for w in d["all"]["warnings"])


def test_baseline_schema(cli, tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    wide, _ = scores_csv(tmp_path)
    _, d, _, _ = run_json(cli, tmp_path, wide, "--human-col", "a1", "--human-col", "a2", "--weights", "linear",
                          "--within-humans", "0.1", "--group", "a3")
    jsonschema.validate(d, schema())
    assert d["all"]["human_baseline"]["metric"] == "linear"


# --- QA attack round 1: baseline_items false passes -------------------------

def _long(tmp_path, name, judge_for):
    """100 items x 2 labelers, long format; judge_for(i, rater, human) gives the judge cell."""
    rng = random.Random(7)
    lines = ["id,rater,human,judge"]
    for i in range(100):
        truth = rng.choice("ab")
        for rater in ("r1", "r2"):
            h = truth if rng.random() < 0.85 else ("b" if truth == "a" else "a")
            lines.append(f"{i},{rater},{h},{judge_for(i, rater, h, truth)}")
    return write(tmp_path / name, "\n".join(lines) + "\n")


def test_judge_blank_only_on_rows_it_got_wrong_fails(cli, tmp_path):
    # QA long-row-blanks: the item count stays, the pairs the judge got wrong disappear.
    wrong = lambda i, r, h, t: t if i % 4 else ("b" if t == "a" else "a")           # noqa: E731
    base = _long(tmp_path, "base.csv", wrong)
    run_json(cli, tmp_path, base, "--rater-col", "rater", name="b.json")
    blanked = _long(tmp_path, "new.csv", lambda i, r, h, t: "" if wrong(i, r, h, t) != h else h)
    code, d, out, _ = run_json(cli, tmp_path, blanked, "--rater-col", "rater", "--baseline", tmp_path / "b.json",
                               "--max-kappa-drop", "0.05")
    assert d["dataset"]["n_items"] > 80 and code == 1
    assert "have no judge label now" in out


def test_judge_blank_swap_fails(cli, tmp_path):
    # QA blank-swap: blank on 30 easy items before, on 30 hard items now; same count.
    easy = list(range(30))
    hard = list(range(30, 60))
    def make(name, blanks):
        rows = ["id,human,judge"]
        for i in range(200):
            h = "ab"[i % 2]
            j = "" if i in blanks else (h if i not in hard else "ab"[(i + 1) % 2])
            rows.append(f"{i},{h},{j}")
        return write(tmp_path / name, "\n".join(rows) + "\n")
    run_json(cli, tmp_path, make("base.csv", easy), name="b.json")
    code, _, out, _ = run_json(cli, tmp_path, make("new.csv", hard), "--baseline", tmp_path / "b.json",
                               "--max-kappa-drop", "0.05")
    assert code == 1 and "30 judge-vs-human pair(s) the baseline analysed" in out


def test_dropped_rows_fail_even_with_any(cli, tmp_path, base):
    f = edited(tmp_path, "dropped.csv", lambda rows: rows.__setitem__(slice(None), [r for r in rows
                                                                                    if r["human"] == r["judge"]]))
    code, _, out, _ = run_json(cli, tmp_path, f, "--baseline", base, "--max-kappa-drop", "0.05",
                               "--baseline-data", "any")
    assert code == 1 and "fewer judge-vs-human pairs than the baseline" in out


def test_blank_ids_exit_2(cli, tmp_path):
    f = write(tmp_path / "b.csv", "id,human,judge\n,a,a\n ,b,b\n3,a,a\n")
    code, _, err = cli("agreement", f)
    assert code == 2 and "2 row(s) have an empty id" in err


def test_undefined_resamples_fail_the_kappa_gate(cli, tmp_path):
    # QA: 20 items, one 'fail': about 36% of resamples have no 'fail', so kappa is undefined there.
    f = write(tmp_path / "k.csv", "id,human,judge\n" + "".join(f"{i},pass,pass\n" for i in range(19)) + "19,fail,fail\n")
    code, d, out, _ = run_json(cli, tmp_path, f, "--min-kappa", "0.8")
    assert d["all"]["kappa"]["value"] == 1.0 and d["all"]["kappa"]["ci95"] == [None, None]
    assert code == 1 and "kappa CI lower bound undefined" in out


def test_undefined_resamples_fail_a_lower_basis_recall_gate(cli, tmp_path):
    f = write(tmp_path / "r.csv", "id,human,judge\n" + "".join(f"{i},pass,pass\n" for i in range(40))
              + "".join(f"f{i},fail,fail\n" for i in range(3)))
    code, d, _, _ = run_json(cli, tmp_path, f, "--min-recall", "fail=0.9", "--gate-basis", "lower")
    assert d["all"]["per_label"]["fail"]["recall_ci"] == [None, None] and code == 1
    assert cli("agreement", f, "--min-recall", "fail=0.9")[0] == 0          # point basis: recall is 1.0


# --- QA attack round 2 ---------------------------------------------------------

def test_wilson_known_values():
    from judgeproof.agreement import wilson
    assert wilson(10, 10, 0.95) == pytest.approx((0.72247, 1.0), abs=1e-5)
    assert wilson(0, 10, 0.95) == pytest.approx((0.0, 0.27753), abs=1e-5)
    lo, hi = wilson(43, 148, 0.95)
    assert lo == pytest.approx(0.2234, abs=1e-4) and hi == pytest.approx(0.3682, abs=1e-4)


def test_recall_interval_is_the_wider_of_bootstrap_and_wilson(cli, tmp_path):
    from judgeproof.agreement import wilson
    # A rare, well-caught label: 15 'fail', all caught. The bootstrap alone says [1.0, 1.0].
    f = write(tmp_path / "w.csv", "id,human,judge\n" + "".join(f"{i},pass,pass\n" for i in range(285))
              + "".join(f"f{i},fail,fail\n" for i in range(15)))
    code, d, _, _ = run_json(cli, tmp_path, f, "--min-recall", "fail=0.9", "--gate-basis", "lower")
    lo, hi = d["all"]["per_label"]["fail"]["recall_ci"]
    assert lo == pytest.approx(wilson(15, 15, 0.95)[0]) and hi == 1.0
    assert code == 1                                         # 0.796 < 0.9: no pass on luck
    assert cli("agreement", f, "--min-recall", "fail=0.9")[0] == 0            # point basis unchanged
    _, d2, _, _ = run_json(cli, tmp_path, SW, name="sw.json")
    for st in d2["all"]["per_label"].values():
        w = wilson(round(st["recall"] * st["human_count"]), st["human_count"], 0.95)
        assert st["recall_ci"][0] <= w[0] + 1e-12 and st["recall_ci"][1] >= w[1] - 1e-12


def test_baseline_without_judge_blank_skips_the_pair_check(cli, tmp_path):
    def blank(rows):
        for r in rows[:10]:
            r["judge"] = ""
    f = edited(tmp_path, "blank10.csv", blank)
    run_json(cli, tmp_path, f, name="b.json")
    d = json.loads((tmp_path / "b.json").read_text())
    del d["dataset"]["judge_blank"]
    write(tmp_path / "b.json", json.dumps(d))
    code, out, _ = cli("agreement", f, "--baseline", tmp_path / "b.json", "--max-kappa-drop", "0.05")
    assert code == 0 and "only the number of pairs is compared" in out


def test_look_alike_ids_warn_but_stay_apart(cli, tmp_path):
    f = write(tmp_path / "ids.csv", "id,human,judge\na,x,x\na ,y,y\nb,x,y\n")
    _, d, _, _ = run_json(cli, tmp_path, f)
    assert d["dataset"]["n_items"] == 3
    assert any("ids differ only by spaces" in w and "'a' and 'a '" in w for w in d["all"]["warnings"])


# --- simulation verdict fixes ---------------------------------------------------

def test_wilson_uses_items_not_pairs_for_panels(cli, tmp_path):
    from judgeproof.agreement import wilson
    # 30 items labelled 'fail' by a panel of 3 identical labelers, all caught: 90 pairs but 30 items.
    rows = ["id,a1,a2,a3,judge"] + [f"f{i},fail,fail,fail,fail" for i in range(30)]
    rows += [f"p{i},pass,pass,pass,pass" for i in range(70)]
    f = write(tmp_path / "panel.csv", "\n".join(rows) + "\n")
    _, d, _, _ = run_json(cli, tmp_path, f, "--human-col", "a1", "--human-col", "a2", "--human-col", "a3")
    lo, _ = d["all"]["per_label"]["fail"]["recall_ci"]
    assert lo == pytest.approx(wilson(30, 30, 0.95)[0]) and lo < wilson(90, 90, 0.95)[0]
    single = write(tmp_path / "single.csv", "id,human,judge\n" + "".join(f"f{i},fail,fail\n" for i in range(30))
                   + "".join(f"p{i},pass,pass\n" for i in range(70)))
    _, d1, _, _ = run_json(cli, tmp_path, single, name="s.json")
    assert d1["all"]["per_label"]["fail"]["recall_ci"][0] == pytest.approx(lo)       # one label per item: same


def test_weighted_kappa_near_one_on_few_items_warns(cli, tmp_path):
    wide, _ = scores_csv(tmp_path, n=150, raters=1, blank=0)
    rows = (tmp_path / "wide.csv").read_text().splitlines()
    good = [rows[0]] + [",".join([r.split(",")[0], r.split(",")[1], r.split(",")[1]]) for r in rows[1:]]
    f = write(tmp_path / "good.csv", "\n".join(good) + "\n")
    _, d, _, _ = run_json(cli, tmp_path, f, "--human-col", "a1", "--weights", "quadratic", "--label-order", "1,2,3,4,5")
    assert d["all"]["kappa_weighted"]["value"] >= 0.8
    assert any("lower end of its CI is optimistic" in w for w in d["all"]["warnings"])
    _, d2, _, _ = run_json(cli, tmp_path, f, "--human-col", "a1", name="n.json")
    assert d2["all"]["kappa"]["ci95"] == d["all"]["kappa"]["ci95"]


def test_a_few_single_labeled_items_dont_trigger_the_random_sample_warning(cli, tmp_path):
    import warnings
    rng = random.Random(9)
    rows = ["id,a1,a2,judge"]
    for i in range(300):
        h = rng.choice("ab")
        j = h if rng.random() < 0.8 else ("b" if h == "a" else "a")
        rows.append(f"{i},{h},{h if i >= 5 else ''},{h if i < 5 else j}")   # 5 single-labeled items, all agreeing
    f = write(tmp_path / "p.csv", "\n".join(rows) + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)           # numpy must stay quiet
        code, d, _, _ = run_json(cli, tmp_path, f, "--human-col", "a1", "--human-col", "a2")
    assert code == 0 and not any("random sample" in w for w in d["all"]["warnings"])


def test_no_runtime_warnings_on_normal_runs(cli, tmp_path):
    # numpy 2 on macOS arm64 raised spurious divide/overflow/invalid warnings in the bootstrap matmuls.
    import warnings
    wide, _ = scores_csv(tmp_path)
    pb = write(tmp_path / "pb.csv", "id,verdict_ab,verdict_ba\n" + "".join(f"q{i},A,{'B' if i % 5 == 0 else 'A'}\n"
                                                                          for i in range(50)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert cli("agreement", BIN, "--group", "category")[0] == 0
        assert cli("agreement", wide, "--human-col", "a1", "--human-col", "a2", "--human-col", "a3",
                   "--weights", "quadratic", "--within-humans", "0.5")[0] == 0
        assert cli("position-bias", pb)[0] == 0
