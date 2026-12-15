# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""How many human labels do you need before kappa means something?

Two ways in:

  From a pilot set of labels you already have (any number of label values):
      judgeproof labels-needed --pilot labels.csv
  From a guess, before labeling anything (pass/fail style labels):
      judgeproof labels-needed --kappa 0.75 --minority 0.46

It simulates labeling n items many times from the pilot's confusion matrix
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

from .agreement import InputError, kappa, label_order
from .labels import LabelMatcher
from .labels import read as read_dataset
from .settings import SettingsError, layered, load_tables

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
    are labeled, over `sims` simulated label sets drawn from `cells`."""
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


def resolve(args):
    """Settings for one run: flag > file ([labels], [labels_needed]) > default."""
    tables, where = load_tables(["labels", "labels_needed"], getattr(args, "config", None))
    g = lambda name: getattr(args, name, None)                                    # noqa: E731
    s, _ = layered("labels_needed", tables, where, {
        "pilot": (g("pilot"), "--pilot"), "kappa": (g("kappa"), "--kappa"), "minority": (g("minority"), "--minority"),
        "judge_minority": (g("judge_minority"), "--judge-minority"), "width": (g("width"), "--width"),
        "n": (g("n"), "--n"), "sims": (g("sims"), "--sims"), "reps": (g("reps"), "--reps"), "seed": (g("seed"), "--seed")})
    lab, _ = layered("labels", tables, where, {
        "id_col": (g("id_col"), "--id-col"), "human_cols": (g("human_col"), "--human-col"),
        "judge_col": (g("judge_col"), "--judge-col")})
    if g("ignore_case") is not None:
        lab["case_sensitive"] = not args.ignore_case
    return s, lab, where


def run(args) -> int:
    try:
        s, lab, where = resolve(args)
        if s["pilot"]:
            matcher = LabelMatcher(lab["case_sensitive"], lab["aliases"], lab["missing_values"])
            ds = read_dataset(s["pilot"], id_col=lab["id_col"], human_cols=lab["human_cols"], judge_col=lab["judge_col"],
                              rater_col=lab["rater_col"], matcher=matcher)
            rows = ds.pairs
            labels = label_order(rows)
            ix = {lab: i for i, lab in enumerate(labels)}
            cm = np.zeros((len(labels), len(labels)))
            for _, h, j, _ in rows:
                cm[ix[h], ix[j]] += 1
            cells = cm / cm.sum()
            pilot_kappa = float(kappa(cm))
            source = (f"pilot {s['pilot']}: {len(rows)} labels, kappa {pilot_kappa:.3f}, "
                      "human label shares " + ", ".join(f"{lab} {cm[i].sum() / cm.sum():.0%}" for lab, i in ix.items()))
            notes = ds.warnings
        else:
            if s["kappa"] is None or s["minority"] is None:
                raise InputError("give either --pilot labels.csv, or both --kappa and --minority")
            cells = binary_cells(s["kappa"], s["minority"], s["judge_minority"])
            jm = s["minority"] if s["judge_minority"] is None else s["judge_minority"]
            source = (f"assumed: kappa {s['kappa']}, minority label {s['minority']:.0%} of human labels, "
                      f"{jm:.0%} of judge labels (two labels)")
            notes = []
    except (OSError, InputError, SettingsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if where:
        print(f"settings: {where}")
    for msg in notes:
        print(f"warning: {msg}")
    args.width, args.sims, args.reps, args.seed = s["width"], s["sims"], s["reps"], s["seed"]
    args.n = s["n"]
    grid = args.n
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
