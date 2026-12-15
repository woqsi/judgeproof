# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Cross-checks to 1e-9 (plan 4.6; acceptance criteria 1 and 2 on woqsi/ops#8).

- kappa (unweighted, linear, quadratic) against scikit-learn's `cohen_kappa_score`, with
  `labels=` the declared label order (declared-but-unused labels count, contract 3.1);
- alpha human-human and judge-human against the `krippendorff` package: nominal = "nominal",
  quadratic = "interval" on positions, linear = a callable abs(a - b) metric (reply O7);
- the new intervals reuse the 0.2.0 resample weights (contract 2.6, reply section 2).

Many random tables go through one run as groups (contract 2.4: groups carry every field `all`
has). A few go through as single runs, so the `all` path is checked on its own too.
Normal suite: 150 tables per measure. Nightly (`slow`): 1,000, as the plan asks.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import sklearn.metrics as sk

from ..qa.agree import agree, write_csv
from . import ref

try:
    import krippendorff  # dev extra; krippendorff >= 0.9 (callable metrics) needs Python 3.11+
except ImportError:      # pragma: no cover - only on Python 3.10, where the dev extra leaves it out
    krippendorff = None

KRIPPENDORFF_OPTIONAL = sys.version_info < (3, 11)

TOL = 1e-9
LABELS6 = ["bad", "poor", "fair", "good", "great", "superb"]


def _random_tables(rng, count, labels, *, max_n=150):
    """count tables as lists of (human, judge) using random subsets of `labels` and skewed marginals."""
    tables = []
    k = len(labels)
    for _ in range(count):
        used = sorted(rng.choice(k, size=rng.integers(2, k + 1), replace=False))
        n = int(rng.integers(12, max_n))
        p = rng.dirichlet(np.full(len(used), rng.choice([0.4, 1.0, 3.0])))
        h = rng.choice(used, size=n, p=p)
        noise = rng.random(n) < rng.uniform(0.05, 0.7)
        shift = rng.choice([-1, 1], size=n) * rng.integers(1, 3, size=n)
        j = np.where(noise, np.clip(h + shift, used[0], used[-1]), h)
        j = np.array([min(used, key=lambda u: abs(u - x)) for x in j])   # judge stays on used labels
        tables.append([(labels[a], labels[b]) for a, b in zip(h, j)])
    return tables


def _grouped_csv(path, tables):
    rows = []
    for g, t in enumerate(tables):
        rows += [[f"g{g:04d}-{n:04d}", h, j, f"g{g:04d}"] for n, (h, j) in enumerate(t)]
    return write_csv(path, ["id", "human", "judge", "grp"], rows)


def _sk_kappa(t, weights=None, labels=None):
    h, j = zip(*t)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = sk.cohen_kappa_score(h, j, weights=weights, labels=labels)
    return None if v is None or math.isnan(v) else float(v)


def _close(got, want, what):
    if want is None:
        assert got is None, f"{what}: reference is undefined, report says {got} (expected null)"
    else:
        assert got is not None, f"{what}: report is null, reference {want}"
        assert abs(float(got) - want) <= TOL, f"{what}: report {got!r} != reference {want!r}"


def _report_value(rep, key):
    v = rep.get(key)
    return None if v is None else v.get("value")


# ---------------------------------------------------------------- the reference itself

def test_reference_kappa_matches_sklearn():
    rng = np.random.default_rng(1)
    for t in _random_tables(rng, 300, LABELS6):
        ix = {lab: n for n, lab in enumerate(LABELS6)}
        cm = np.zeros((6, 6))
        for h, j in t:
            cm[ix[h], ix[j]] += 1
        for w in (None, "linear", "quadratic"):
            mine = float(ref.kappa_cm(cm, ref.disagreement(np.arange(6), w)))
            want = _sk_kappa(t, w, LABELS6)
            if want is None:
                assert math.isnan(mine)
            else:
                assert abs(mine - want) < 1e-12


def _krippendorff():
    """The package, or a skip on Python 3.10 (where the dev extra can't install it). On 3.11+ it must be there."""
    if krippendorff is None:
        if KRIPPENDORFF_OPTIONAL:
            pytest.skip("krippendorff>=0.9 needs Python 3.11+; alpha is checked against it on 3.11-3.13, and on "
                        "every version against the brute-force pairwise definition")
        pytest.fail("krippendorff is missing: install the dev extra (pip install -e '.[dev]')")
    return krippendorff


_DELTA = {"nominal": lambda a, b: (a != b).astype(float), "interval": lambda a, b: (a - b) ** 2,
          "linear": lambda a, b: np.abs(a - b)}


def _alpha_bruteforce(data, metric):
    """Krippendorff's alpha straight from its pairwise definition, with no coincidence matrix and no package:
    data is raters x units with NaN for missing; only units with 2+ values count (pairable values).
        D_o = 1/n * sum over units u of 1/(m_u - 1) * sum over ordered pairs i != j in u of delta(v_i, v_j)
        D_e = 1/(n (n - 1)) * sum over ordered pairs i != j of all pairable values of delta(v_i, v_j)
        alpha = 1 - D_o / D_e        (None when D_e is 0: a single value everywhere)"""
    delta = _DELTA[metric]
    units = [col[~np.isnan(col)] for col in np.asarray(data, dtype=float).T]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    vals = np.concatenate(units)
    n = len(vals)
    d_o = sum(delta(u[:, None], u[None, :]).sum() / (len(u) - 1) for u in units) / n
    d_e = delta(vals[:, None], vals[None, :]).sum() / (n * (n - 1))
    return None if d_e == 0 else float(1 - d_o / d_e)


def _random_reliability(rng):
    k = int(rng.integers(2, 6))
    m = int(rng.integers(2, 6))
    n = int(rng.integers(5, 80))
    data = rng.integers(0, k, size=(m, n)).astype(float)
    data[rng.random((m, n)) < 0.3] = np.nan
    return k, n, data


def test_reference_alpha_matches_bruteforce():
    """Package-free twin of the krippendorff check below: runs on every Python version."""
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(200):
        k, n, data = _random_reliability(rng)
        if np.sum((~np.isnan(data)).sum(0) >= 2) < 2 or len(np.unique(data[~np.isnan(data)])) < 2:
            continue
        o = sum(ref.unit_coincidence(data[~np.isnan(data[:, u]), u].astype(int), k) for u in range(n))
        for w, metric in (("nominal", "nominal"), ("quadratic", "interval"), ("linear", "linear")):
            want = _alpha_bruteforce(data, metric)
            mine = float(ref.alpha_o(o, ref.disagreement(np.arange(k), w)))
            assert want is not None and abs(mine - want) < 1e-9, (w, mine, want)
            checked += 1
    assert checked > 300


def test_reference_alpha_matches_krippendorff():
    kr = _krippendorff()
    rng = np.random.default_rng(2)
    for _ in range(200):
        k, n, data = _random_reliability(rng)
        if np.sum((~np.isnan(data)).sum(0) >= 2) < 2 or len(np.unique(data[~np.isnan(data)])) < 2:
            continue
        o = sum(ref.unit_coincidence(data[~np.isnan(data[:, u]), u].astype(int), k) for u in range(n))
        for w, level in (("nominal", "nominal"), ("quadratic", "interval"), ("linear", _linear_metric)):
            want = kr.alpha(reliability_data=data, level_of_measurement=level,
                                      value_domain=np.arange(k, dtype=float))
            mine = float(ref.alpha_o(o, ref.disagreement(np.arange(k), w)))
            assert abs(mine - want) < 1e-9, (w, mine, want)


def _linear_metric(v1, v2, i1, i2, n_v, dtype=np.float64):
    return np.abs(v1 - v2).astype(dtype)


# ---------------------------------------------------------------- kappa through the CLI

def _kappa_crosscheck(tmp_path, count, seed):
    rng = np.random.default_rng(seed)
    tables = _random_tables(rng, count, LABELS6)
    path = _grouped_csv(tmp_path / "tables.csv", tables)
    order = ",".join(LABELS6)
    problems = []
    for weights in ("none", "linear", "quadratic"):
        flags = ["--group", "grp", "--weights", weights]
        if weights != "none":
            flags += ["--label-order", order]
        run = agree(path, *flags, workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        groups = run.report.get("groups")
        assert isinstance(groups, dict) and len(groups) == count, "every group must be under `groups` (contract 2.4)"
        for g, t in enumerate(tables):
            rep = groups[f"g{g:04d}"]
            try:
                _close(_report_value(rep, "kappa"), _sk_kappa(t), f"g{g:04d} kappa")
                if weights == "none":
                    assert rep.get("kappa_weighted") is None, "kappa_weighted must be null with weights = none"
                else:
                    _close(_report_value(rep, "kappa_weighted"), _sk_kappa(t, weights, LABELS6),
                           f"g{g:04d} {weights} kappa")
                    assert rep["kappa_weighted"].get("weights") == weights
            except AssertionError as exc:
                problems.append(str(exc))
    assert not problems, f"{len(problems)} mismatches, first 5:\n" + "\n".join(problems[:5])


def test_kappa_matches_sklearn_on_random_tables(tmp_path):
    _kappa_crosscheck(tmp_path, 150, seed=10)


@pytest.mark.slow
def test_kappa_matches_sklearn_on_1000_random_tables(tmp_path):
    _kappa_crosscheck(tmp_path, 1000, seed=11)


@pytest.mark.parametrize("weights", ["none", "linear", "quadratic"])
def test_kappa_matches_sklearn_single_runs(tmp_path, weights):
    """The `all` report on its own, no groups."""
    rng = np.random.default_rng({"none": 20, "linear": 21, "quadratic": 22}[weights])
    for n, t in enumerate(_random_tables(rng, 8, LABELS6)):
        path = write_csv(tmp_path / f"t{n}.csv", ["id", "human", "judge"],
                         [[f"i{x:04d}", h, j] for x, (h, j) in enumerate(t)])
        flags = ["--weights", weights] + (["--label-order", ",".join(LABELS6)] if weights != "none" else [])
        run = agree(path, *flags, workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        _close(_report_value(run.report["all"], "kappa"), _sk_kappa(t), "kappa")
        if weights != "none":
            _close(_report_value(run.report["all"], "kappa_weighted"), _sk_kappa(t, weights, LABELS6), weights)


@pytest.mark.parametrize("weights", ["linear", "quadratic"])
def test_numeric_labels_use_values_as_positions(tmp_path, weights):
    """Reply section 2: with no label_order and all-numeric labels, position = numeric value, so a
    3-vs-5 miss is 2 apart even when nobody said 4. sklearn agrees when given the full integer range."""
    rng = np.random.default_rng(30)
    scale = ["1", "2", "3", "5", "7"]           # 4 and 6 never used
    tables = _random_tables(rng, 40, scale)
    path = _grouped_csv(tmp_path / "num.csv", tables)
    run = agree(path, "--group", "grp", "--weights", weights, workdir=tmp_path)
    assert run.code == 0 and run.report, run.explain()
    full = [str(v) for v in range(1, 8)]
    for g, t in enumerate(tables):
        _close(_report_value(run.report["groups"][f"g{g:04d}"], "kappa_weighted"),
               _sk_kappa(t, weights, full), f"g{g:04d}")


def test_numeric_decimal_and_negative_positions(tmp_path):
    """Values, not ranks: -1, 0, 0.5, 2 are uneven steps (reference from the value positions)."""
    rng = np.random.default_rng(31)
    scale = ["-1", "0", "0.5", "2"]
    pos = np.array([-1, 0, 0.5, 2])
    t = _random_tables(rng, 1, scale, max_n=300)[0]
    path = write_csv(tmp_path / "dec.csv", ["id", "human", "judge"], [[f"i{n}", h, j] for n, (h, j) in enumerate(t)])
    for weights in ("linear", "quadratic"):
        run = agree(path, "--weights", weights, workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        ix = {lab: n for n, lab in enumerate(scale)}
        cm = np.zeros((4, 4))
        for h, j in t:
            cm[ix[h], ix[j]] += 1
        want = float(ref.kappa_cm(cm, ref.disagreement(pos, weights)))
        _close(_report_value(run.report["all"], "kappa_weighted"), want, weights)


def test_two_labels_weighted_equals_unweighted(tmp_path):
    rng = np.random.default_rng(32)
    t = _random_tables(rng, 1, ["fail", "pass"], max_n=200)[0]
    path = write_csv(tmp_path / "pf.csv", ["id", "human", "judge"], [[f"i{n}", h, j] for n, (h, j) in enumerate(t)])
    for weights in ("linear", "quadratic"):
        run = agree(path, "--weights", weights, "--label-order", "fail,pass", workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        a = run.report["all"]
        assert abs(a["kappa_weighted"]["value"] - a["kappa"]["value"]) <= TOL


def test_unused_label_inside_the_order_changes_weighted_kappa_at_the_end_does_not(tmp_path):
    """Contract 3.1: every declared label is a position. An unused interior label moves the others
    apart; an unused end label changes nothing (the weights are scale-free)."""
    rng = np.random.default_rng(33)
    t = _random_tables(rng, 1, ["a", "b", "d"], max_n=300)[0]
    path = write_csv(tmp_path / "abd.csv", ["id", "human", "judge"], [[f"i{n}", h, j] for n, (h, j) in enumerate(t)])
    val = {}
    for name, order in (("plain", "a,b,d"), ("interior", "a,b,c,d"), ("end", "a,b,d,e")):
        run = agree(path, "--weights", "quadratic", "--label-order", order, workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        val[name] = run.report["all"]["kappa_weighted"]["value"]
        _close(val[name], _sk_kappa(t, "quadratic", order.split(",")), name)
        cm = run.report["all"]["confusion_rows_human_cols_judge"]
        labels = run.report["all"]["labels"]
        for unused in set(order.split(",")) - {"a", "b", "d"}:
            assert unused in labels, "declared-but-unused labels appear in the confusion matrix (contract 3.1)"
            u = labels.index(unused)
            assert all(v == 0 for v in cm[u]) and all(row[u] == 0 for row in cm)
    assert abs(val["plain"] - val["end"]) <= TOL
    assert abs(val["plain"] - val["interior"]) > 1e-6


# ---------------------------------------------------------------- alpha through the CLI

def _random_panels(rng, count, labels, max_raters=4):
    """count panels: list of items (humans tuple with None for blanks, judge)."""
    panels = []
    k = len(labels)
    for _ in range(count):
        m = int(rng.integers(2, max_raters + 1))
        n = int(rng.integers(15, 90))
        used = sorted(rng.choice(k, size=rng.integers(2, k + 1), replace=False))
        p = rng.dirichlet(np.full(len(used), 1.5))
        truth = rng.choice(used, size=n, p=p)
        acc = rng.uniform(0.4, 0.95)
        items = []
        for t in truth:
            hs = []
            for _r in range(m):
                v = t if rng.random() < acc else rng.choice(used)
                hs.append(labels[v] if rng.random() > 0.25 else None)
            if sum(h is not None for h in hs) == 0:
                hs[0] = labels[t]
            j = t if rng.random() < rng.uniform(0.4, 0.95) else rng.choice(used)
            items.append((tuple(hs), labels[j]))
        panels.append(items)
    return panels


def _ref_alphas(items, pos, level):
    """Reference values (human-human, judge-human) on the overlap items: the krippendorff package where it is
    installed (Python 3.11+), else the brute-force pairwise definition (Python 3.10)."""
    overlap = [it for it in items if sum(h is not None for h in it[0]) >= 2]
    if len(overlap) < 2:
        return None, None
    m = max(len(it[0]) for it in items)
    hh = np.full((m, len(overlap)), np.nan)
    jh_j, jh_h = [], []
    for u, (hs, j) in enumerate(overlap):
        for r, h in enumerate(hs):
            if h is not None:
                hh[r, u] = pos[h]
                jh_j.append(pos[j])
                jh_h.append(pos[h])
    jh = np.array([jh_j, jh_h], dtype=float)
    dom = np.array(sorted(set(pos.values())), dtype=float)

    def a(data):
        vals = data[~np.isnan(data)]
        if len(np.unique(vals)) < 2:
            return None
        if krippendorff is None and KRIPPENDORFF_OPTIONAL:
            return _alpha_bruteforce(data, "linear" if callable(level) else level)
        return float(_krippendorff().alpha(reliability_data=data, level_of_measurement=level, value_domain=dom))
    return a(hh), a(jh)


def _alpha_crosscheck(tmp_path, count, seed):
    rng = np.random.default_rng(seed)
    labels = LABELS6[:5]
    pos = {lab: float(n) for n, lab in enumerate(labels)}
    panels = _random_panels(rng, count, labels)
    m = max(len(it[0]) for p in panels for it in p)
    rows = []
    for g, items in enumerate(panels):
        for n, (hs, j) in enumerate(items):
            hs = list(hs) + [None] * (m - len(hs))
            rows.append([f"g{g:04d}-{n:04d}", *["" if h is None else h for h in hs], j, f"g{g:04d}"])
    path = write_csv(tmp_path / "panels.csv", ["id", *[f"ann_{r + 1}" for r in range(m)], "judge", "grp"], rows)
    hc = []
    for r in range(m):
        hc += ["--human-col", f"ann_{r + 1}"]
    problems = []
    for weights, level in (("none", "nominal"), ("quadratic", "interval"), ("linear", _linear_metric)):
        flags = ["--group", "grp", *hc, "--weights", weights]
        if weights != "none":
            flags += ["--label-order", ",".join(labels)]
        run = agree(path, *flags, workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        for g, items in enumerate(panels):
            rep = run.report["groups"][f"g{g:04d}"]
            want_hh, want_jh = _ref_alphas(items, pos, level)
            hb = rep.get("human_baseline")
            n_overlap = sum(sum(h is not None for h in hs) >= 2 for hs, _ in items)
            try:
                if n_overlap < 2:
                    assert hb is None, f"g{g:04d}: human_baseline must be null with {n_overlap} overlap item(s)"
                    continue
                assert hb is not None, f"g{g:04d}: human_baseline is null on wide data with overlap items"
                assert hb.get("metric") == {"none": "nominal"}.get(weights, weights)
                _close(_report_value(hb, "alpha_human_human"), want_hh, f"g{g:04d} {weights} alpha human-human")
                _close(_report_value(hb, "alpha_judge_human"), want_jh, f"g{g:04d} {weights} alpha judge-human")
                if want_hh is not None and want_jh is not None:
                    _close(_report_value(hb, "alpha_difference"), want_jh - want_hh, f"g{g:04d} difference")
            except AssertionError as exc:
                problems.append(str(exc))
    assert not problems, f"{len(problems)} mismatches, first 5:\n" + "\n".join(problems[:5])


def test_alpha_matches_krippendorff_on_random_panels(tmp_path):
    _alpha_crosscheck(tmp_path, 150, seed=40)


@pytest.mark.slow
def test_alpha_matches_krippendorff_on_1000_random_panels(tmp_path):
    _alpha_crosscheck(tmp_path, 1000, seed=41)


# ---------------------------------------------------------------- the new intervals reuse w

def test_weighted_kappa_ci95_uses_the_same_resample_weights(tmp_path):
    """Contract 2.6: new measures reuse the 0.2.0 resample weights; ci95 uses literal 2.5/97.5."""
    rng = np.random.default_rng(50)
    labels = ["1", "2", "3", "4", "5"]
    for n, t in enumerate(_random_tables(rng, 4, labels, max_n=250)):
        path = write_csv(tmp_path / f"w{n}.csv", ["id", "human", "judge"],
                         [[f"i{x:04d}", h, j] for x, (h, j) in enumerate(t)])
        run = agree(path, "--weights", "quadratic", "--label-order", ",".join(labels), "--reps", 2000,
                    workdir=tmp_path)
        assert run.code == 0 and run.report, run.explain()
        want = ref.headline([(f"i{x:04d}", h, j) for x, (h, j) in enumerate(t)], labels, np.arange(5),
                            "quadratic", reps=2000, seed=0)
        got = run.report["all"]["kappa_weighted"]["ci95"]
        assert got is not None and all(abs(a - b) <= TOL for a, b in zip(got, want["kappa_weighted_ci95"])), \
            f"weighted kappa ci95 {got} != same-weights reference {want['kappa_weighted_ci95']}"


def test_alpha_difference_ci_uses_overlap_columns_of_the_same_weights(tmp_path):
    """Reply section 2: the overlap bootstrap takes the overlap items' columns of the same w."""
    rng = np.random.default_rng(51)
    labels = ["pass", "fail", "unsure"]
    items = _random_panels(rng, 1, labels, max_raters=3)[0]
    while sum(sum(h is not None for h in hs) >= 2 for hs, _ in items) < 10:
        items = _random_panels(rng, 1, labels, max_raters=3)[0]
    m = max(len(hs) for hs, _ in items)
    rows = [[f"t{n:05d}", *(list(hs) + [None] * (m - len(hs))), j] for n, (hs, j) in enumerate(items)]
    path = write_csv(tmp_path / "ov.csv", ["id", *[f"ann_{r + 1}" for r in range(m)], "judge"], rows)
    flags = []
    for r in range(m):
        flags += ["--human-col", f"ann_{r + 1}"]
    run = agree(path, *flags, "--reps", 2000, workdir=tmp_path)
    assert run.code == 0 and run.report, run.explain()
    long_rows = [(f"t{n:05d}", h, j) for n, (hs, j) in enumerate(items) for h in hs if h is not None]
    present = sorted({h for _, h, _ in long_rows} | {j for _, _, j in long_rows})
    want = ref.human_baseline(long_rows, present, reps=2000, seed=0)
    hb = run.report["all"]["human_baseline"]
    _close(hb["alpha_difference"]["value"], want["alpha_difference"], "difference")
    got = hb["alpha_difference"]["ci95"]
    exp = want["alpha_difference_ci95"]
    if exp is None:
        assert got is None
    else:
        assert got is not None and all(abs(a - b) <= TOL for a, b in zip(got, exp)), \
            f"alpha difference ci95 {got} != overlap-columns reference {exp}"
