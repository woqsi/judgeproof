# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.2.0 command lines keep working (contract 2.6, acceptance criterion 7, woqsi/ops#8).

The golden file holds what the 0.2.0 release candidate printed for each command line
(`tests/corpus/agreement/golden_0.2.0.json`, built by `python -m tests.corpus.agreement.build --golden`).
0.3.0 must give the same exit code, the same `gate.failures` strings, and bit-identical numbers:
`ci95`, kappa, agreement, `per_label` counts/precision/recall, the confusion matrix. 0.2.0's bare NaN is
stored as null, which is what 0.3.0 writes (reply O4). New warnings may be added; old ones stay.

Then `kappa.ci95` must stay bit-identical with each new non-gating flag on (reply section 3, last row).
"""
from __future__ import annotations

import json
import pathlib

import pytest

from .qa.agree import agree, write_config
from .qa.cli import judgeproof
from .qa.mc import mc_problems

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests/corpus/agreement/golden_0.2.0.json").read_text(encoding="utf-8"))["commands"]
DATA = ROOT / "tests/corpus/agreement/data"
FIX = ROOT / "tests/fixtures"
REPORT_KEYS = ("n_rows", "n_ids", "labels", "confusion_rows_human_cols_judge", "always_majority_baseline")
PER_LABEL_KEYS = ("human_count", "judge_count", "precision", "recall")


def _strict(text):
    def bad(tok):
        raise ValueError(f"non-JSON constant {tok}")
    return json.loads(text, parse_constant=bad)


def _run(argv, tmp_path):
    # Relative paths from the repo root, as recorded: labels-needed prints the pilot path in `source`.
    out = tmp_path / "out.json"
    r = judgeproof(*argv, "--json", out, cwd=ROOT)
    data = _strict(out.read_text(encoding="utf-8")) if out.is_file() else None
    return r, data


def _same_report(got, want, where):
    """The 0.2.0 fields of one agreement report: exact equality."""
    problems = []
    for k in REPORT_KEYS:
        if got.get(k) != want.get(k):
            problems.append(f"{where}.{k}: {got.get(k)!r} != 0.2.0 {want.get(k)!r}")
    for k in ("agreement", "kappa"):
        g, w = got.get(k) or {}, want[k]
        for f in ("value", "ci95"):
            if g.get(f) != w.get(f):
                problems.append(f"{where}.{k}.{f}: {g.get(f)!r} != 0.2.0 {w.get(f)!r}")
    for lab, w in want["per_label"].items():
        g = (got.get("per_label") or {}).get(lab) or {}
        for f in PER_LABEL_KEYS:
            if g.get(f) != w.get(f):
                problems.append(f"{where}.per_label[{lab}].{f}: {g.get(f)!r} != 0.2.0 {w.get(f)!r}")
    missing = [w for w in want["warnings"] if w not in (got.get("warnings") or [])]
    if missing:
        problems.append(f"{where}: 0.2.0 warnings dropped or reworded: {missing}")
    return problems


AGREEMENT = [n for n, c in GOLDEN.items() if c["argv"][0] == "agreement"]
OTHERS = [n for n, c in GOLDEN.items() if c["argv"][0] != "agreement"]


@pytest.mark.parametrize("name", AGREEMENT)
def test_agreement_command_line_unchanged(tmp_path, name):
    g = GOLDEN[name]
    r, data = _run(g["argv"], tmp_path)
    assert r.crash is None, r.explain()
    assert r.code == g["exit"], f"exit {r.code}, 0.2.0 gave {g['exit']}\n{r.explain()}"
    assert data is not None, "no valid JSON report (a bare NaN is not JSON: reply O4)"
    want = g["json"]
    problems = _same_report(data["all"], want["all"], "all")
    groups = [k for k in want if k not in ("all", "gate")]
    for grp in groups:
        if grp not in (data.get("groups") or {}):
            problems.append(f"groups[{grp}] missing")
        else:
            problems += _same_report(data["groups"][grp], want[grp], f"groups[{grp}]")
        if grp in data:   # legacy top-level copy, kept in 0.3.0 when the name doesn't collide
            problems += _same_report(data[grp], want[grp], grp)
        else:
            problems.append(f"legacy top-level group key {grp!r} missing")
    if data.get("gate", {}).get("failures") != want["gate"]["failures"]:
        problems.append(f"gate.failures {data.get('gate', {}).get('failures')!r} != 0.2.0 {want['gate']['failures']!r}")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("name", OTHERS)
def test_other_command_lines_unchanged(tmp_path, name):
    """labels-needed and position-bias: every field 0.2.0 wrote is still there with the same value.

    labels-needed is a simulation: on another numpy than the goldens' its numbers are compared within the
    command's own Monte Carlo error (woqsi/ops#98, tests/qa/mc.py); position-bias stays exact."""
    g = GOLDEN[name]
    r, data = _run(g["argv"], tmp_path)
    assert r.crash is None, r.explain()
    assert r.code == g["exit"], f"exit {r.code}, 0.2.0 gave {g['exit']}\n{r.explain()}"
    assert data is not None
    if g["argv"][0] == "labels-needed":
        problems = mc_problems(data, g["json"], g["argv"])
        assert not problems, "\n".join(problems)
        return

    def walk(w, d, path):
        if isinstance(w, dict):
            assert isinstance(d, dict), f"{path}: {d!r}"
            for k, v in w.items():
                assert k in d, f"{path}.{k} missing"
                walk(v, d[k], f"{path}.{k}")
        elif isinstance(w, list) and w and isinstance(w[0], (dict, list)):
            assert isinstance(d, list) and len(d) == len(w), f"{path}: {d!r}"
            for n, (a, b) in enumerate(zip(w, d)):
                walk(a, b, f"{path}[{n}]")
        else:
            assert d == w, f"{path}: {d!r} != 0.2.0 {w!r}"
    walk(g["json"], data, "$")


def test_mtbench_numbers_locked():
    """Plan 4.6 locks, read off the golden file so the file itself is checked: 87.4%, kappa 0.352
    (CI 0.266-0.437), 29.1% recall on 'weaker'."""
    a = GOLDEN["mtbench-sw"]["json"]["all"]
    assert round(a["agreement"]["value"], 3) == 0.874
    assert round(a["kappa"]["value"], 3) == 0.352
    assert [round(x, 3) for x in a["kappa"]["ci95"]] == [0.266, 0.437]
    assert round(a["per_label"]["weaker"]["recall"], 3) == 0.291


# ---------------------------------------------------------------- non-gating flags keep ci95

NON_GATING = [
    ("weights-quadratic", "scores-groups", ["--weights", "quadratic", "--label-order", "1,2,3,4,5"]),
    ("weights-linear-numeric", "scale-1to10", ["--weights", "linear"]),
    ("confidence-0.9", "mtbench-sw", ["--confidence", "0.9"]),
    ("confidence-0.99", "mtbench-sw", ["--confidence", "0.99"]),
    ("one-human-col", "mtbench-sw", ["--human-col", "human"]),
    ("gate-basis-lower-no-gate", "mtbench-sw", ["--gate-basis", "lower"]),
    ("baseline-data-any-no-baseline", "mtbench-sw", ["--baseline-data", "any"]),
    ("ignore-case-no-collisions", "mtbench-sw", ["--ignore-case"]),
    ("no-ignore-case", "mtbench-sw", ["--no-ignore-case"]),
]


@pytest.mark.parametrize("name,golden,flags", NON_GATING, ids=[n[0] for n in NON_GATING])
def test_kappa_ci95_bit_identical_with_non_gating_flag(tmp_path, name, golden, flags):
    g = GOLDEN[golden]
    r, data = _run(g["argv"] + flags, tmp_path)
    assert r.code == 0 and data, r.explain()
    for k in ("kappa", "agreement"):
        assert data["all"][k]["ci95"] == g["json"]["all"][k]["ci95"], \
            f"{k}.ci95 moved with {flags}: {data['all'][k]['ci95']} != 0.2.0 {g['json']['all'][k]['ci95']}"
        assert data["all"][k]["value"] == g["json"]["all"][k]["value"]


def test_rater_col_keeps_ci95(tmp_path):
    """The long panel with a rater column has the same (id, human, judge) rows as the golden file
    without one, in the same order: numbers must not move."""
    g = GOLDEN["panel-long-norater"]["json"]["all"]
    r = agree(DATA / "panel_long_rater.csv", "--rater-col", "rater", workdir=tmp_path, reps=None)
    assert r.code == 0 and r.report, r.explain()
    for k in ("kappa", "agreement"):
        assert r.report["all"][k]["ci95"] == g[k]["ci95"]
    assert r.report["all"]["confusion_rows_human_cols_judge"] == g["confusion_rows_human_cols_judge"]


def test_settings_file_for_input_check_only_changes_nothing(tmp_path):
    """agreement now reads the settings file (the one compat edge); a file with only [input] must not
    change its numbers."""
    write_config(tmp_path, {"input": {"min_result_coverage": 0.9}})
    g = GOLDEN["mtbench-sw"]["json"]["all"]
    r = agree(FIX / "mtbench_stronger_weaker.csv", workdir=tmp_path, reps=None)
    assert r.code == 0 and r.report, r.explain()
    assert r.report["all"]["kappa"]["ci95"] == g["kappa"]["ci95"]


def test_confidence_0_95_ci_is_a_copy_of_ci95(tmp_path):
    """Reply O3: ci95 uses literal 2.5/97.5; at confidence 0.95, `ci` is a copy of `ci95`."""
    r = agree(FIX / "mtbench_stronger_weaker.csv", workdir=tmp_path, reps=None)
    assert r.code == 0 and r.report, r.explain()
    for k in ("kappa", "agreement"):
        assert r.report["all"][k]["ci"] == r.report["all"][k]["ci95"]
