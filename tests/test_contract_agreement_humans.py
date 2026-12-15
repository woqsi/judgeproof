# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The human baseline and `--within-humans` (items 2/3; woqsi/ops#8 contract 3.2 and reply sections 1, 3, 6.3).

Items 2/3 are cut as a unit if alpha hasn't passed QA's cross-check and lower-tail simulation by the end of
Fri 11 Dec; then this whole file moves to 0.3.1 with them.

Acceptance criteria 2 (several labelers) and 10 (fewer than 100 overlap items -> exit 1); the undefined-
resample rule; the warnings (human alpha below 0.667, overlap under 100, a non-random overlap).
The alpha values themselves are cross-checked against the `krippendorff` package in tests/stats.
"""
from __future__ import annotations

import pathlib
import random
from itertools import combinations

import pytest

from .qa.agree import agree, panel_items, wide, wide_flags, write_config

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/corpus/agreement/data"


def _warn_count(run):
    return len(run.report["all"]["warnings"])


def _within(run):
    cs = run.checks("within_humans")
    assert len(cs) == 1, f"expected one within_humans check\n{run.explain()}"
    return cs[0]


# ---------------------------------------------------------------- criterion 2

def test_criterion2_panel_numbers(tmp_path):
    run = agree(DATA / "panel_wide.csv", *wide_flags(3), "--within-humans", "0.1", workdir=tmp_path, reps=None)
    assert run.report and run.code in (0, 1), run.explain()
    hb = run.report["all"]["human_baseline"]
    import csv

    with (DATA / "panel_wide.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    items = [([r[f"ann_{m}"] for m in (1, 2, 3) if r[f"ann_{m}"]], r["judge"]) for r in rows]
    overlap = [(hs, j) for hs, j in items if len(hs) >= 2]
    assert hb["n_items_overlap"] == len(overlap)
    assert hb["n_pairs_human_human"] == sum(len(hs) * (len(hs) - 1) // 2 for hs, _ in overlap)
    assert hb["metric"] == "nominal"
    assert abs(hb["alpha_difference"]["value"]
               - (hb["alpha_judge_human"]["value"] - hb["alpha_human_human"]["value"])) < 1e-12
    hh = [a == b for hs, _ in overlap for a, b in combinations(hs, 2)]
    jh = [h == j for hs, j in overlap for h in hs]
    # Decided on ops#8 (round 1, item 4): Krippendorff's observed agreement from the coincidence matrix, so an
    # item with m labels adds its agreeing ordered pairs with weight 1/(m-1) and counts m values.
    from collections import Counter
    agree_w = sum(sum(c * (c - 1) for c in Counter(hs).values()) / (len(hs) - 1) for hs, _ in overlap)
    observed = agree_w / sum(len(hs) for hs, _ in overlap)
    assert abs(hb["agreement_human_human"]["value"] - observed) < 1e-12, "Krippendorff's observed agreement"
    assert hh, "overlap pairs exist"
    assert abs(hb["agreement_judge_human"]["value"] - sum(jh) / len(jh)) < 1e-12
    c = _within(run)
    lo = hb["alpha_difference"]["ci"][0]
    assert c["value"] == lo and c["basis"] == "lower" and abs(abs(c["threshold"]) - 0.1) < 1e-12
    assert c["passed"] is (lo >= -0.1)
    out = run.out.stdout.lower()
    assert "alpha" in out, "the terminal prints human-human alpha next to judge-human alpha"


@pytest.mark.parametrize("acc_j,expect", [(0.97, 0), (0.55, 1)])
def test_criterion2_gate_passes_good_and_fails_bad_judge(tmp_path, acc_j, expect):
    items = panel_items(300, humans=2, acc_h=0.85, acc_j=acc_j, seed=1)
    run = agree(wide(tmp_path / "p.csv", items), *wide_flags(2), "--within-humans", "0.1", workdir=tmp_path,
                reps=None)
    assert run.code == expect, run.explain()
    assert _within(run)["passed"] is (expect == 0)
    if expect:
        assert "[FAIL]" in run.out.stdout


def test_within_humans_from_the_file(tmp_path):
    items = panel_items(300, humans=2, acc_h=0.85, acc_j=0.55, seed=2)
    path = wide(tmp_path / "p.csv", items)
    write_config(tmp_path, {"labels": {"human_cols": ["ann_1", "ann_2"]}, "agreement": {"within_humans": 0.1}})
    run = agree(path, workdir=tmp_path)
    assert run.code == 1 and _within(run)["passed"] is False, run.explain()


@pytest.mark.parametrize("weights", ["linear", "quadratic"])
def test_metric_follows_weights(tmp_path, weights):
    rnd = random.Random(3)
    items = []
    for _ in range(200):
        t = rnd.randint(1, 5)
        hs = tuple(str(min(5, max(1, t + rnd.choice([0, 0, 0, 1, -1])))) for _ in range(2))
        items.append((hs, str(min(5, max(1, t + rnd.choice([0, 0, 1, -1]))))))
    run = agree(wide(tmp_path / "o.csv", items), *wide_flags(2), "--weights", weights, workdir=tmp_path)
    assert run.code == 0, run.explain()
    assert run.report["all"]["human_baseline"]["metric"] == weights


# ---------------------------------------------------------------- criterion 10 and the floor

@pytest.mark.parametrize("n_overlap,expect", [(99, 1), (100, 0), (5, 1)])
def test_criterion10_needs_100_overlap_items(tmp_path, n_overlap, expect):
    """Reply O5: fewer than 100 overlap items -> exit 1, even for a perfect judge (Eng: 5 items gave CI [0, 0])."""
    rnd = random.Random(4)
    items = []
    for n in range(300):
        t = "fail" if rnd.random() < 0.4 else "pass"
        h2 = t if n < n_overlap else None
        items.append(((t, h2), t))
    run = agree(wide(tmp_path / "f.csv", items), *wide_flags(2), "--within-humans", "0.1", workdir=tmp_path)
    assert run.report["all"]["human_baseline"]["n_items_overlap"] == n_overlap
    assert run.code == expect, run.explain()
    assert _within(run)["passed"] is (expect == 0)
    if expect:
        assert any(str(n_overlap) in f for f in run.report["gate"]["failures"]), "the failure names N"


def test_mostly_undefined_resamples_give_a_null_interval_and_fail(tmp_path):
    """Reply O5 b: more than (1 - confidence)/2 of resamples undefined -> interval null, gate fails."""
    items = [(("pass", "pass"), "pass")] * 99 + [(("fail", "fail"), "fail")]
    run = agree(wide(tmp_path / "u.csv", items), *wide_flags(2), "--within-humans", "0.1", workdir=tmp_path,
                reps=2000)
    hb = run.report["all"]["human_baseline"]
    assert hb["alpha_human_human"]["value"] == 1 and hb["alpha_judge_human"]["value"] == 1
    assert hb["alpha_difference"]["ci"] in (None, [None, None])
    assert run.code == 1 and _within(run)["passed"] is False, run.explain()


def test_no_multi_labeled_item_is_exit2(tmp_path):
    items = [((h, None), j) for (h, _), j in panel_items(150, seed=5)]
    run = agree(wide(tmp_path / "s.csv", items), *wide_flags(2), "--within-humans", "0.1", workdir=tmp_path)
    assert run.code == 2, run.explain()


def test_human_baseline_null_with_one_overlap_item(tmp_path):
    items = [(("pass", "pass"), "pass")] + [((h, None), j) for (h, _), j in panel_items(150, seed=6)]
    run = agree(wide(tmp_path / "s.csv", items), *wide_flags(2), workdir=tmp_path)
    assert run.code == 0 and run.report["all"]["human_baseline"] is None, run.explain()


# ---------------------------------------------------------------- warnings

def test_labelers_who_disagree_get_a_warning(tmp_path):
    """Human-human alpha below 0.667 (Krippendorff's convention)."""
    bad = agree(wide(tmp_path / "b.csv", panel_items(300, acc_h=0.7, acc_j=0.7, seed=7)), *wide_flags(2),
                workdir=tmp_path)
    good = agree(wide(tmp_path / "g.csv", panel_items(300, acc_h=0.97, acc_j=0.7, seed=7)), *wide_flags(2),
                 workdir=tmp_path)
    assert bad.report["all"]["human_baseline"]["alpha_human_human"]["value"] < 0.667
    assert good.report["all"]["human_baseline"]["alpha_human_human"]["value"] > 0.8
    assert _warn_count(bad) > _warn_count(good)


def test_small_overlap_warns(tmp_path):
    def panel(n_overlap, seed):
        items = panel_items(300, seed=seed)
        return [(hs if n < n_overlap else (hs[0], None), j) for n, (hs, j) in enumerate(items)]
    few = agree(wide(tmp_path / "f.csv", panel(60, 8)), *wide_flags(2), workdir=tmp_path)
    many = agree(wide(tmp_path / "m.csv", panel(200, 8)), *wide_flags(2), workdir=tmp_path)
    assert _warn_count(few) > _warn_count(many)


def test_non_random_overlap_warns(tmp_path):
    """QA A9 (cuttable with 2/3): second labels only where the judge and the first labeler disagreed
    (an adjudication queue) bias judge-human alpha on the overlap."""
    rnd = random.Random(9)
    base = panel_items(600, acc_h=0.9, acc_j=0.85, seed=9)
    adjud = [((hs[0], hs[1] if (hs[0] != j or rnd.random() < 0.08) else None), j) for hs, j in base]
    n_ov = sum(h2 is not None for (_h1, h2), _j in adjud)
    rand_ix = set(rnd.sample(range(600), n_ov))
    random_ov = [((hs[0], hs[1] if n in rand_ix else None), j) for n, (hs, j) in enumerate(base)]
    a = agree(wide(tmp_path / "a.csv", adjud), *wide_flags(2), workdir=tmp_path)
    r = agree(wide(tmp_path / "r.csv", random_ov), *wide_flags(2), workdir=tmp_path)
    assert n_ov >= 100
    assert _warn_count(a) > _warn_count(r), "warn: the double-labeled items may not be a random sample"
