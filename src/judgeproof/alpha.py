# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Krippendorff's alpha, and the human-vs-human baseline built on it.

alpha = 1 - (n - 1) * sum(o * d) / sum(n_c * n_k * d), on the coincidence
matrix o (Krippendorff). A unit with m values adds each ordered pair of its
values with weight 1 / (m - 1); units with one value add nothing. n_c are the
row sums of o and n their total. The distance d follows `weights`:
nominal 0/1, linear |p_c - p_k|, quadratic (p_c - p_k)^2 on the label
positions (quadratic is Krippendorff's "interval" metric on positions;
linear has no name of his, so we never call it "ordinal").

Everything is a sum over units, so per-item coincidence matrices stack and
the bootstrap resamples them with the same item weights as kappa.

The human baseline, on the items with 2+ human labels ("overlap"):
  human-human  one unit per overlap item, holding its human labels
  judge-human  one unit per (overlap item, human label): (judge, human)
  difference   judge-human minus human-human, on the same items
"""
from __future__ import annotations

import numpy as np

OVERLAP_FLOOR = 100      # --within-humans needs this many overlap items (the 100 of the wide-CI warning)
TENTATIVE = 0.667        # Krippendorff's convention: below it, don't draw even tentative conclusions


def distances(k: int, weights: str, positions=None) -> np.ndarray:
    if weights == "none":
        return 1.0 - np.eye(k)
    p = np.asarray(positions, dtype=float)
    d = np.abs(p[:, None] - p[None, :])
    return d if weights == "linear" else d**2


def alpha(o, d):
    """Alpha from coincidence matrices (one or a stack). NaN when undefined
    (no pairable values, or every value the same)."""
    o = np.asarray(o, dtype=float)
    n_c = o.sum(axis=-1)
    n = n_c.sum(axis=-1)
    observed = (o * d).sum(axis=(-2, -1))
    expected = (n_c[..., :, None] * n_c[..., None, :] * d).sum(axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1 - (n - 1) * observed / expected
    return np.where((expected <= 1e-12) | (n < 2), np.nan, a)


def raw_agreement(o):
    o = np.asarray(o, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.trace(o, axis1=-2, axis2=-1) / o.sum(axis=(-2, -1))


def unit(values, k) -> np.ndarray:
    """Coincidence matrix of one unit (a list of label indices)."""
    o = np.zeros((k, k))
    m = len(values)
    if m < 2:
        return o
    counts = np.bincount(values, minlength=k).astype(float)
    o += np.outer(counts, counts)
    o[np.diag_indices(k)] -= counts          # ordered pairs of *different* values in the unit
    return o / (m - 1)


def item_matrices(humans_by_item, judge_by_item, k):
    """Per-item coincidence matrices for human-human and judge-human."""
    hh = np.stack([unit(h, k) for h in humans_by_item])
    jh = np.zeros_like(hh)
    for n, (h, j) in enumerate(zip(humans_by_item, judge_by_item)):
        for v in h:
            jh[n, j, v] += 1
            jh[n, v, j] += 1
    return hh, jh


def interval(samples, lo_pct, hi_pct, max_undefined):
    """Percentile interval; None when more than `max_undefined` of the
    resamples are undefined (the tail itself would be undefined)."""
    bad = np.isnan(samples)
    if bad.mean() > max_undefined or bad.all():
        return [None, None]
    lo, hi = np.percentile(samples[~bad], [lo_pct, hi_pct])
    return [float(lo), float(hi)]


def baseline(items, labels, w_overlap, confidence, weights="none", positions=None):
    """The human_baseline block.

    items: list of (human label list, judge label) for the overlap items, in
    the same order as the columns of `w_overlap` (reps x items)."""
    ix = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    humans = [np.array([ix[h] for h in hs]) for hs, _ in items]
    judges = [ix[j] for _, j in items]
    hh, jh = item_matrices(humans, judges, k)
    d = distances(k, weights, positions)
    flat = lambda m: m.reshape(len(items), -1)                          # noqa: E731
    # numpy 2 on macOS arm64 (Accelerate) can raise spurious floating-point flags inside these
    # integer-valued matmuls; the results are exact, so silence them.
    with np.errstate(all="ignore"):
        boot_hh = (w_overlap @ flat(hh)).reshape(-1, k, k)
        boot_jh = (w_overlap @ flat(jh)).reshape(-1, k, k)
    lo_pct, hi_pct = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100

    def est(point, samples):
        point = float(point)
        ci95 = interval(samples, 2.5, 97.5, 0.025)
        ci = ci95 if confidence == 0.95 else interval(samples, lo_pct, hi_pct, (1 - confidence) / 2)
        return {"value": None if np.isnan(point) else point, "ci95": ci95, "ci": list(ci)}

    a_hh, a_jh = alpha(hh.sum(0), d), alpha(jh.sum(0), d)
    b_hh, b_jh = alpha(boot_hh, d), alpha(boot_jh, d)
    return {
        "n_items_overlap": len(items),
        "n_pairs_human_human": int(sum(len(h) * (len(h) - 1) // 2 for h in humans)),
        "metric": "nominal" if weights == "none" else weights,
        "alpha_human_human": est(a_hh, b_hh),
        "alpha_judge_human": est(a_jh, b_jh),
        "alpha_difference": est(a_jh - a_hh, b_jh - b_hh),
        "agreement_human_human": est(raw_agreement(hh.sum(0)), raw_agreement(boot_hh)),
        "agreement_judge_human": est(raw_agreement(jh.sum(0)), raw_agreement(boot_jh)),
    }
