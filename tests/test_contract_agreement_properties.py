# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Properties of `agreement` 0.3.0 that must hold for any data (hypothesis; woqsi/ops#8 contract 2.2, 3.1, 3.2).

- row order does not change any number (ids are sorted before resampling);
- Cohen's kappa is symmetric: swapping the human and judge columns keeps it;
- renaming labels one-to-one keeps kappa and agreement;
- an unused label at the end of `label_order` keeps weighted kappa;
- the same panel in wide and long (with rater) format gives the same numbers;
- the fingerprint depends on human labels only.
"""
from __future__ import annotations

import random

from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import strategies as st

from .qa.agree import agree, long, single, wide, wide_flags, write_csv

LABELS = ["a", "b", "c", "d"]
# Each example runs the CLI twice: few examples, fixed seed, no shrinking (a failure prints its example as found).
SETTINGS = settings(max_examples=20, deadline=None, derandomize=True, phases=[Phase.explicit, Phase.generate],
                    suppress_health_check=[HealthCheck.function_scoped_fixture])

pairs_st = st.lists(st.tuples(st.sampled_from(LABELS[:3]), st.sampled_from(LABELS[:3])), min_size=20, max_size=120)


def _vals(rep):
    a = rep["all"]
    return (a["agreement"]["value"], a["agreement"]["ci95"], a["kappa"]["value"], a["kappa"]["ci95"])


@SETTINGS
@given(pairs=pairs_st, seed=st.integers(0, 10_000))
def test_row_order_changes_nothing(tmp_path, pairs, seed):
    ids = [f"i{n:04d}" for n in range(len(pairs))]
    rows = [[i, h, j] for i, (h, j) in zip(ids, pairs)]
    a = agree(write_csv(tmp_path / "a.csv", ["id", "human", "judge"], rows), workdir=tmp_path)
    random.Random(seed).shuffle(rows)
    b = agree(write_csv(tmp_path / "b.csv", ["id", "human", "judge"], rows), workdir=tmp_path)
    assert a.code == b.code == 0, b.explain()
    assert _vals(a.report) == _vals(b.report)
    assert a.report["dataset"]["fingerprint"] == b.report["dataset"]["fingerprint"]


@SETTINGS
@given(pairs=pairs_st)
def test_kappa_is_symmetric(tmp_path, pairs):
    a = agree(single(tmp_path / "a.csv", pairs), workdir=tmp_path)
    b = agree(single(tmp_path / "b.csv", [(j, h) for h, j in pairs]), workdir=tmp_path)
    ka, kb = a.report["all"]["kappa"]["value"], b.report["all"]["kappa"]["value"]
    assert (ka is None and kb is None) or abs(ka - kb) < 1e-12


@SETTINGS
@given(pairs=pairs_st, perm=st.permutations(["x", "y", "z"]))
def test_renaming_labels_keeps_kappa(tmp_path, pairs, perm):
    m = dict(zip(LABELS[:3], perm))
    a = agree(single(tmp_path / "a.csv", pairs), workdir=tmp_path)
    b = agree(single(tmp_path / "b.csv", [(m[h], m[j]) for h, j in pairs]), workdir=tmp_path)
    assert _vals(a.report) == _vals(b.report)


@SETTINGS
@given(pairs=st.lists(st.tuples(st.sampled_from("1234"), st.sampled_from("1234")), min_size=20, max_size=120),
       weights=st.sampled_from(["linear", "quadratic"]))
def test_unused_end_label_keeps_weighted_kappa(tmp_path, pairs, weights):
    p = single(tmp_path / "s.csv", pairs)
    a = agree(p, "--weights", weights, "--label-order", "1,2,3,4", workdir=tmp_path)
    b = agree(p, "--weights", weights, "--label-order", "0,1,2,3,4,5", workdir=tmp_path)
    va, vb = a.report["all"]["kappa_weighted"]["value"], b.report["all"]["kappa_weighted"]["value"]
    assert (va is None and vb is None) or abs(va - vb) < 1e-9


panel_st = st.lists(st.tuples(st.tuples(st.sampled_from(["p", "f"]), st.one_of(st.none(), st.sampled_from(["p", "f"]))),
                              st.sampled_from(["p", "f"])), min_size=20, max_size=100)


@SETTINGS
@given(items=panel_st)
def test_wide_and_long_agree(tmp_path, items):
    w = agree(wide(tmp_path / "w.csv", items), *wide_flags(2), workdir=tmp_path)
    lg = agree(long(tmp_path / "l.csv", items), "--rater-col", "rater", workdir=tmp_path)
    assert w.code == lg.code == 0, lg.explain()
    assert _vals(w.report) == _vals(lg.report)
    assert w.report["dataset"]["fingerprint"] == lg.report["dataset"]["fingerprint"]
    hw, hl = w.report["all"]["human_baseline"], lg.report["all"]["human_baseline"]
    assert (hw is None) == (hl is None)
    if hw:
        for k in ("alpha_human_human", "alpha_judge_human", "alpha_difference"):
            assert hw[k] == hl[k], k


@SETTINGS
@given(pairs=pairs_st, other=st.lists(st.sampled_from(LABELS), min_size=120, max_size=120))
def test_fingerprint_ignores_the_judge(tmp_path, pairs, other):
    a = agree(single(tmp_path / "a.csv", pairs), workdir=tmp_path)
    b = agree(single(tmp_path / "b.csv", [(h, other[n]) for n, (h, _) in enumerate(pairs)]), workdir=tmp_path)
    assert a.report["dataset"]["fingerprint"] == b.report["dataset"]["fingerprint"]
