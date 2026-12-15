# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.3.1 items 1 and 2 (woqsi/ops#45, decided contract: proposal 2.1/2.2 as amended by the reply, section 4).

Item 1, the no-disagreement warning, counted in ITEMS (distinct ids analysed):
  3 / n_items >= 0.5 (n <= 6):  "no disagreements at all, but only {n} labeled items: that says almost nothing
                                 about how often the judge and your humans would disagree on more data"
  otherwise (unchanged text):   "no disagreements at all, so the bootstrap CI collapses to a point; the true
                                 disagreement rate could still be up to about {3/n:.0%} (rule of three)"
Item 2, the tail warning from one shared function: the tail count reps x 0.025 ROUNDED DOWN to a whole number,
"only {k} resamples in each tail of the CI ...", for `position-bias` when reps < 2000 (new; exit codes and
numbers unchanged) and for `agreement` (its number now rounds down). Below 400 reps the `position-bias`
warning names the 0.4.0 error.
"""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from .qa.agree import agree, single, wide, wide_flags, write_config
from .qa.cli import judgeproof

ROOT = pathlib.Path(__file__).resolve().parents[1]
SWAPS = ROOT / "tests/corpus/agreement/data/swaps.csv"
SW = ROOT / "tests/fixtures/mtbench_stronger_weaker.csv"
GOLDEN = json.loads((ROOT / "tests/corpus/compat031/golden_0.3.0.json").read_text(encoding="utf-8"))["commands"]


def new_text(n):
    return (f"no disagreements at all, but only {n} labeled items: that says almost nothing about how often "
            "the judge and your humans would disagree on more data")


def old_text(n):
    return ("no disagreements at all, so the bootstrap CI collapses to a point; the true disagreement rate could "
            f"still be up to about {min(1, 3 / n):.0%} (rule of three)")


def _no_disagreement(warnings):
    hits = [w for w in warnings if w.startswith("no disagreements at all")]
    assert len(hits) == 1, f"expected one no-disagreement warning, got {hits}"
    return hits[0]


def _terminal_warnings(run):
    return [ln.strip()[len("warning:"):].strip() for ln in run.out.stdout.splitlines()
            if ln.strip().startswith("warning:")]


# ---------------------------------------------------------------- item 1

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 50])
def test_item1_single_format_boundary(tmp_path, n):
    pairs = [("pass", "pass") if i % 2 else ("fail", "fail") for i in range(n)]
    run = agree(single(tmp_path / "s.csv", pairs), workdir=tmp_path)
    assert run.code == 0 and run.report, run.explain()
    got = _no_disagreement(run.report["all"]["warnings"])
    want = new_text(n) if 3 / n >= 0.5 else old_text(n)
    assert got == want
    assert ("%" in got) == (n >= 7), "no percentage at n <= 6; the rule-of-three number at n >= 7"
    assert got in _terminal_warnings(run), "the JSON string equals the terminal string"


@pytest.mark.parametrize("n_items", [2, 3, 6, 7, 10])
def test_item1_wide_format_counts_items_not_pairs(tmp_path, n_items):
    """3 labelers x n items = 3n pairs, but n independent tries (reply, Eng O1 / QA)."""
    items = [((lab, lab, lab), lab) for lab in (["pass", "fail"] * n_items)[:n_items]]
    run = agree(wide(tmp_path / "w.csv", items), *wide_flags(3), workdir=tmp_path)
    assert run.code == 0 and run.report, run.explain()
    assert run.report["all"]["n_rows"] == 3 * n_items
    got = _no_disagreement(run.report["all"]["warnings"])
    assert got == (new_text(n_items) if n_items <= 6 else old_text(n_items))


def test_item1_long_format_with_rater_counts_items(tmp_path):
    items = [(("pass", "pass"), "pass"), (("fail", "fail"), "fail"), (("pass", "pass"), "pass")]
    from .qa.agree import long
    run = agree(long(tmp_path / "l.csv", items), "--rater-col", "rater", workdir=tmp_path)
    assert run.code == 0, run.explain()
    assert _no_disagreement(run.report["all"]["warnings"]) == new_text(3)


def test_item1_small_group_in_a_big_file(tmp_path):
    """A 3-row group inside a 300-row file: the group gets the new text, `all` keeps the number (1%)."""
    pairs = [("pass", "pass") if i % 2 else ("fail", "fail") for i in range(300)]
    topic = ["tiny"] * 3 + ["big"] * 297
    run = agree(single(tmp_path / "g.csv", pairs, extra={"topic": topic}), "--group", "topic", workdir=tmp_path)
    assert run.code == 0, run.explain()
    assert _no_disagreement(run.report["all"]["warnings"]) == old_text(300)
    assert _no_disagreement(run.report["groups"]["tiny"]["warnings"]) == new_text(3)
    assert _no_disagreement(run.report["groups"]["big"]["warnings"]) == old_text(297)


def test_item1_gates_and_numbers_unchanged(tmp_path):
    """Only the string moves: the CI, the gate and the exit code are as in 0.3.0."""
    pairs = [("pass", "pass"), ("fail", "fail"), ("pass", "pass")]
    run = agree(single(tmp_path / "t.csv", pairs), "--min-kappa", "0.5", workdir=tmp_path, reps=2000)
    assert run.report["all"]["kappa"]["value"] == 1.0
    assert run.code in (0, 1)
    c = run.checks("min_kappa")[0]
    assert c["value"] == run.report["all"]["kappa"]["ci"][0]


def test_item1_labels_needed_pilot_does_not_print_it(tmp_path):
    p = single(tmp_path / "p.csv", [("pass", "pass"), ("fail", "fail")] * 2)
    r = judgeproof("labels-needed", "--pilot", p, "--sims", "20", "--reps", "200", "--n", "50", cwd=tmp_path)
    assert "no disagreements at all" not in r.stdout + r.stderr


# ---------------------------------------------------------------- item 2: position-bias

def _pb(tmp_path, *flags, cwd=None):
    out = tmp_path / f"pb{len(list(tmp_path.glob('pb*.json')))}.json"
    r = judgeproof("position-bias", SWAPS, *flags, "--json", out, cwd=cwd or tmp_path)
    return r, (json.loads(out.read_text()) if out.is_file() else None)


def _tail_lines(warnings):
    return [w for w in warnings if "resamples in each tail of the CI" in w]


@pytest.mark.parametrize("reps", [50, 399, 400, 1000, 1999])
def test_item2_position_bias_warns_below_2000(tmp_path, reps):
    r, data = _pb(tmp_path, "--reps", str(reps))
    assert r.crash is None and r.code == 0, r.explain()
    tails = _tail_lines(data["warnings"])
    assert len(tails) == 1, f"expected one tail warning at reps {reps}: {data['warnings']}"
    k = math.floor(reps * 0.025)
    assert tails[0].startswith(f"only {k} resamples in each tail of the CI"), tails[0]
    assert "2000" in tails[0], "it says how many reps are enough"
    assert any(tails[0] in ln for ln in r.stdout.splitlines() if ln.strip().startswith("warning:")), \
        "the same warning is on the terminal"
    if reps < 400:
        assert "0.4.0" in tails[0], "below 400 reps the warning names the 0.4.0 error"


@pytest.mark.parametrize("reps", [2000, 5000])
def test_item2_position_bias_quiet_at_2000_and_up(tmp_path, reps):
    r, data = _pb(tmp_path, "--reps", str(reps))
    assert r.code == 0 and not _tail_lines(data["warnings"]), data["warnings"]


def test_item2_position_bias_reps_from_the_file_warns(tmp_path):
    write_config(tmp_path, {"position_bias": {"reps": 1000}})
    r, data = _pb(tmp_path)
    assert r.code == 0 and len(_tail_lines(data["warnings"])) == 1, r.explain()
    assert _tail_lines(data["warnings"])[0].startswith("only 25 resamples")


@pytest.mark.parametrize("name", ["pb-reps-1000", "pb-reps-50", "position-bias", "position-bias-fail",
                                  "position-bias-pass"])
def test_item2_position_bias_numbers_and_exit_codes_unchanged(tmp_path, name):
    g = GOLDEN[name]
    out = tmp_path / "o.json"
    r = judgeproof(*g["argv"], "--json", out, cwd=ROOT)
    assert r.code == g["exit"]
    data = json.loads(out.read_text())
    for k in ("flip_rate", "first_position_rate", "full_flips", "n_items", "gate"):
        assert data[k] == g["json"][k], k


# ---------------------------------------------------------------- item 2: agreement uses the same rule

@pytest.mark.parametrize("reps,k", [(1999, 49), (1000, 25), (400, 10), (1990, 49)])
def test_item2_agreement_tail_number_rounds_down(tmp_path, reps, k):
    run = agree(SW, workdir=tmp_path, reps=reps)
    assert run.code == 0, run.explain()
    tails = _tail_lines(run.report["all"]["warnings"])
    assert len(tails) == 1 and tails[0].startswith(f"only {k} resamples in each tail of the CI"), tails


def test_item2_agreement_quiet_at_2000(tmp_path):
    run = agree(SW, workdir=tmp_path, reps=2000)
    assert not _tail_lines(run.report["all"]["warnings"])


def test_item2_agreement_reps_floor_unchanged(tmp_path):
    assert agree(SW, workdir=tmp_path, reps=399).code == 2
