# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Reference statistics for the 0.3.0 tests, written from the contract (woqsi/ops#8), not from Eng's code.

- Cohen's kappa, unweighted and weighted, on any position vector (contract 3.1).
- Krippendorff's alpha from per-item coincidence matrices (contract 3.2).
- The 0.2.0 bootstrap: `default_rng(seed).multinomial(n_ids, 1/n_ids, size=reps)` over ids in
  sorted order. The contract requires every new measure to reuse these weights, and the overlap
  bootstrap to use the overlap items' columns of the same weights (reply section 2).

The independent cross-checks against scikit-learn and the `krippendorff` package live in
test_crosscheck.py; this module is checked against both there too.
"""
from __future__ import annotations

import re

import numpy as np

NUMERIC = re.compile(r"-?\d+(\.\d+)?", re.ASCII)


def is_numeric(label: str) -> bool:
    """Contract 3.1 (reply): ASCII `-?\\d+(\\.\\d+)?` only."""
    return NUMERIC.fullmatch(label) is not None


def disagreement(pos, weights):
    """d[i, j] for label positions `pos`: 0/1, |pi-pj| or (pi-pj)^2 (normalisation cancels)."""
    pos = np.asarray(pos, dtype=float)
    diff = pos[:, None] - pos[None, :]
    if weights in (None, "none", "nominal"):
        return (diff != 0).astype(float)
    if weights == "linear":
        return np.abs(diff)
    if weights == "quadratic":
        return diff ** 2
    raise ValueError(weights)


def kappa_cm(cm, d):
    """Cohen's (weighted) kappa from confusion matrices (..., k, k), rows human, cols judge.
    1 - sum(d*O)/sum(d*E) with E from each side's own marginals. NaN when undefined."""
    cm = np.asarray(cm, dtype=float)
    n = cm.sum(axis=(-2, -1))
    rows = cm.sum(axis=-1) / n[..., None]
    cols = cm.sum(axis=-2) / n[..., None]
    obs = (cm * d).sum(axis=(-2, -1)) / n
    exp = np.einsum("...i,...j,ij->...", rows, cols, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 1 - obs / exp
    return np.where(np.isclose(exp, 0), np.nan, k)


def unit_coincidence(values, k):
    """Coincidence matrix of one unit holding `values` (label indices); empty if fewer than 2."""
    o = np.zeros((k, k))
    m = len(values)
    if m < 2:
        return o
    counts = np.bincount(values, minlength=k).astype(float)
    o += np.outer(counts, counts)
    o[np.diag_indices(k)] -= counts
    return o / (m - 1)


def alpha_o(o, d):
    """Krippendorff's alpha from coincidence matrices (..., k, k): 1 - (n-1) sum(o d) / sum(n_c n_k d)."""
    o = np.asarray(o, dtype=float)
    n_c = o.sum(axis=-1)
    n = n_c.sum(axis=-1)
    num = (o * d).sum(axis=(-2, -1))
    den = np.einsum("...i,...j,ij->...", n_c, n_c, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1 - (n - 1) * num / den
    return np.where(np.isclose(den, 0), np.nan, a)


def item_model(rows):
    """rows: (id, human, judge) with one judge label per id. Returns ids (sorted), {id: [humans]}, {id: judge}."""
    humans, judge = {}, {}
    for i, h, j in rows:
        humans.setdefault(i, []).append(h)
        judge[i] = j
    return sorted(humans), humans, judge


def boot_weights(n_ids, reps, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_ids, np.full(n_ids, 1 / n_ids), size=reps)


def pct(samples, lo=2.5, hi=97.5, undefined_limit=None):
    """Percentile interval over defined samples. With `undefined_limit` (a share), return None when
    more resamples than that are undefined (contract reply, Eng O5 b)."""
    s = np.asarray(samples, dtype=float)
    ok = s[~np.isnan(s)]
    if undefined_limit is not None and (len(s) - len(ok)) > undefined_limit * len(s):
        return None
    if not len(ok):
        return None
    a, b = np.percentile(ok, [lo, hi])
    return [float(a), float(b)]


def headline(rows, labels, pos=None, weights=None, reps=2000, seed=0):
    """Kappa (unweighted and, if weights, weighted) with the 0.2.0 bootstrap. labels: list; pos: positions."""
    ix = {lab: n for n, lab in enumerate(labels)}
    k = len(labels)
    ids = sorted({r[0] for r in rows})
    p = {i: n for n, i in enumerate(ids)}
    tables = np.zeros((len(ids), k, k))
    for i, h, j in rows:
        tables[p[i], ix[h], ix[j]] += 1
    w = boot_weights(len(ids), reps, seed)
    with np.errstate(all="ignore"):     # numpy 2 / macOS Accelerate: spurious flags on an exact matmul
        boot = (w @ tables.reshape(len(ids), -1)).reshape(reps, k, k)
    cm = tables.sum(0)
    d0 = disagreement(np.arange(k), None)
    # Every gating interval is null when more than 2.5% of resamples are undefined (ops#8, round 1 decision).
    out = {"kappa": float(kappa_cm(cm, d0)), "kappa_ci95": pct(kappa_cm(boot, d0), undefined_limit=0.025)}
    if weights not in (None, "none"):
        d = disagreement(pos, weights)
        out["kappa_weighted"] = float(kappa_cm(cm, d))
        out["kappa_weighted_ci95"] = pct(kappa_cm(boot, d), undefined_limit=0.025)
    return out


def human_baseline(rows, labels, pos=None, weights=None, reps=2000, seed=0, confidence=0.95):
    """Alpha human-human, judge-human and their difference on the overlap items (items with 2+ human
    labels), with the overlap items' columns of the 0.2.0 weights. rows: (id, human, judge)."""
    ix = {lab: n for n, lab in enumerate(labels)}
    k = len(labels)
    ids, humans, judge = item_model(rows)
    d = disagreement(pos if pos is not None else np.arange(k), weights)
    overlap = [n for n, i in enumerate(ids) if len(humans[i]) >= 2]
    o_hh = np.zeros((len(ids), k, k))
    o_jh = np.zeros((len(ids), k, k))
    for n in overlap:
        i = ids[n]
        hv = [ix[h] for h in humans[i]]
        o_hh[n] = unit_coincidence(np.array(hv), k)
        for h in hv:
            o_jh[n] += unit_coincidence(np.array([ix[judge[i]], h]), k)
    hh = float(alpha_o(o_hh.sum(0), d))
    jh = float(alpha_o(o_jh.sum(0), d))
    w = boot_weights(len(ids), reps, seed)[:, overlap]
    bh = alpha_o(np.einsum("rn,nij->rij", w, o_hh[overlap]), d)
    bj = alpha_o(np.einsum("rn,nij->rij", w, o_jh[overlap]), d)
    tail = (1 - confidence) / 2
    return {"n_items_overlap": len(overlap), "alpha_human_human": hh, "alpha_judge_human": jh,
            "alpha_difference": jh - hh,
            "alpha_difference_ci95": pct(bj - bh, undefined_limit=0.025),
            "alpha_difference_ci": pct(bj - bh, 100 * tail, 100 * (1 - tail), undefined_limit=tail)}
