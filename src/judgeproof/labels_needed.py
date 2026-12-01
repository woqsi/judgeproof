# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""How many human labels do you need before kappa means something?

Two ways in:

  From a pilot set of labels you already have (any number of label values):
      judgeproof labels-needed --pilot labels.csv
  From a guess, before labelling anything (pass/fail style labels):
      judgeproof labels-needed --kappa 0.75 --minority 0.46

It simulates labelling n items many times from the pilot's confusion matrix
(or from the kappa and label balance you give), bootstraps a 95% CI for kappa
each time, and reports the median CI width for each n. CI width falls roughly
as c / sqrt(n), so it also tells you about how many labels give the width you
ask for with --width (default 0.2, i.e. +/- 0.1).

Rare labels need far more data. On the MT-Bench reproduction in examples/,
a balanced label set needed about 170 labels for a width of 0.2; a 15% rare
label needed about 700.
"""
from __future__ import annotations

import json
import math
import sys
import warnings

import numpy as np

from .agreement import InputError, kappa, label_order, read_labels

DEFAULT_GRID = (25, 50, 100, 200, 400, 800, 1600)


def binary_cells(kappa_value: float, minority: float, judge_minority: float | None = None) -> np.ndarray:
    """2x2 cell probabilities (rows: human, cols: judge; index 0 = majority
    label) for a given kappa and the share of the minority label on each side."""
    p = minority
    q = minority if judge_minority is None else judge_minority
    for name, v in (("--minority", p), ("--judge-minority", q)):
        if not 0 < v < 1:
            raise InputError(f"{name} must be between 0 and 1, got {v}")
    p_e = p * q + (1 - p) * (1 - q)
    p_o = kappa_value * (1 - p_e) + p_e
    p11 = (p_o - 1 + p + q) / 2          # both say the minority label
    p10 = p - p11                         # human minority, judge majority
    p01 = q - p11
    p00 = 1 - p11 - p10 - p01
    cells = np.array([[p00, p01], [p10, p11]])
    if (cells < -1e-12).any():
        raise InputError(
            f"kappa {kappa_value} is not possible with these label shares "
            f"(human minority {p:.0%}, judge minority {q:.0%})")
    return np.clip(cells, 0, None) / np.clip(cells, 0, None).sum()


def median_ci_width(cells: np.ndarray, n: int, sims: int, reps: int, rng) -> dict:
    """Median width of a 95% percentile-bootstrap CI for kappa when n items
    are labelled, over `sims` simulated label sets drawn from `cells`."""
    k = cells.shape[0]
    flat = cells.ravel()
    counts = rng.multinomial(n, flat, size=sims)                       # (sims, k*k)
    boot = rng.multinomial(n, counts / n, size=(reps, sims))           # (reps, sims, k*k)
    kb = kappa(boot.reshape(reps, sims, k, k))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices when kappa is undefined
        lo = np.nanpercentile(kb, 2.5, axis=0)
        hi = np.nanpercentile(kb, 97.5, axis=0)
    width = hi - lo
    undefined = int(np.isnan(kappa(counts.reshape(sims, k, k))).sum())
    ok = width[~np.isnan(width)]
    return {
        "n": n,
        "median_width": float(np.median(ok)) if len(ok) else float("nan"),
        "iqr": [float(x) for x in np.percentile(ok, [25, 75])] if len(ok) else [float("nan")] * 2,
        "undefined_kappa_share": undefined / sims,
    }


def estimate(cells: np.ndarray, grid=DEFAULT_GRID, width: float = 0.2, sims: int = 200, reps: int = 1000,
             seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows = [median_ci_width(cells, n, sims, reps, rng) for n in grid]
    # c in width ~= c / sqrt(n), fitted where the approximation holds (n >= 100)
    fit = [r["median_width"] * math.sqrt(r["n"]) for r in rows if r["n"] >= 100 and not math.isnan(r["median_width"])]
    c = float(np.median(fit)) if fit else float("nan")
    needed = math.ceil((c / width) ** 2) if not math.isnan(c) else None
    return {"grid": rows, "c": c, "target_width": width, "labels_needed": needed}


def run(args) -> int:
    try:
        if args.pilot:
            rows, _ = read_labels(args.pilot, None, args.human_col, args.judge_col, args.id_col)
            labels = label_order(rows)
            ix = {lab: i for i, lab in enumerate(labels)}
            cm = np.zeros((len(labels), len(labels)))
            for _, h, j, _ in rows:
                cm[ix[h], ix[j]] += 1
            cells = cm / cm.sum()
            pilot_kappa = float(kappa(cm))
            source = (f"pilot {args.pilot}: {len(rows)} labels, kappa {pilot_kappa:.3f}, "
                      "human label shares " + ", ".join(f"{lab} {cm[i].sum() / cm.sum():.0%}" for lab, i in ix.items()))
        else:
            if args.kappa is None or args.minority is None:
                raise InputError("give either --pilot labels.csv, or both --kappa and --minority")
            cells = binary_cells(args.kappa, args.minority, args.judge_minority)
            jm = args.minority if args.judge_minority is None else args.judge_minority
            source = (f"assumed: kappa {args.kappa}, minority label {args.minority:.0%} of human labels, "
                      f"{jm:.0%} of judge labels (two labels)")
        if not 0 < args.width < 2:
            raise InputError("--width must be between 0 and 2")
    except (OSError, InputError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    grid = sorted(set(args.n)) if args.n else DEFAULT_GRID
    result = estimate(cells, grid, args.width, args.sims, args.reps, args.seed)
    print("labels needed for a usable kappa CI")
    print(source)
    print(f"({args.sims} simulated label sets per row, {args.reps} bootstrap resamples each)\n")
    print("  labels   median 95% CI width on kappa   (middle half of runs)")
    for r in result["grid"]:
        note = ""
        if r["undefined_kappa_share"] > 0:
            note = f"   kappa undefined in {r['undefined_kappa_share']:.0%} of runs"
        print(f"  {r['n']:>6}   {r['median_width']:>6.2f}                           "
              f"({r['iqr'][0]:.2f} to {r['iqr'][1]:.2f}){note}")
    if result["labels_needed"] is not None:
        print(f"\nfor a CI width of {args.width:.2f} (+/- {args.width / 2:.2f}): about {result['labels_needed']:,} labels"
              f"  (width ~= {result['c']:.2f} / sqrt(n))")
    minority_share = float(min(cells.sum(axis=1)))
    if minority_share < 0.2:
        print("warning: your rarest label is under 20% of human labels; below about 100 labels "
              "the bootstrap CI itself is optimistic (it covers the truth less than 95% of the time)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(dict(result, source=source), f, indent=2)
        print(f"\nwrote {args.json}")
    return 0
