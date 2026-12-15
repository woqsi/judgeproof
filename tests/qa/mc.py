# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Compare a `labels-needed` report with its golden within the command's own Monte Carlo error (woqsi/ops#98).

`labels-needed` is a simulation. Its draws come from numpy's random generator, whose streams can change between
numpy releases (2.2.6 and 2.5.5 give different draws for the same seed), so a golden recorded on one numpy can't
be bit-exact on another. Changing numpy is then like changing the seed, and the golden is checked the same way.

- On a numpy listed in `exact_on_numpy` (the one the goldens were recorded and verified on), on the platform they
  were recorded on (EXACT_PLATFORM), every field is exact, as before. The same numpy on another platform is not
  bit-identical: on GitHub's Linux x86-64 runners numpy 2.2.6 gives c = 2.6048 for the balanced golden's 2.5980
  (staging CI run 48576404812, woqsi/ops#113), well inside the band below.
- On any other numpy, or another platform:
  - structure stays exact: keys, `source`, `target_width`, the grid's `n` values;
  - two derived numbers stay exact, because they follow from the simulated ones: `c` is the median of
    `median_width * sqrt(n)` over the grid points with n >= 100, and `labels_needed` is `ceil((c / width) ** 2)`;
  - every simulated field (`c`, `labels_needed`, and each grid point's `median_width`, `iqr` and
    `undefined_kappa_share`) must lie within K * sqrt(2) * sd of the golden, except the `iqr` ends at n < 100:
    quartiles of CI widths on 25 or 50 items are heavy-tailed (one seed in 70 moves 7 sd on the rare-label
    golden) and don't feed `c`, so they only have to hold the median (0 <= lo <= median_width <= hi).
    `sd` is that field's seed-to-seed standard deviation, measured over 200 seeds and stored in
    `labels_needed_spread.json` (rebuild it with `python -m tests.corpus.agreement.spread`). sqrt(2): the golden
    is itself one draw, so the difference of two draws has sd * sqrt(2).
  - Floors: `labels_needed` may move by 1 label (rounding); an `undefined_kappa_share` by 2 simulations.
    A field that never moved over 200 seeds stays exact.

K = 5 was measured on woqsi/ops#98 (QA): 800 runs on other seeds (1200-1399) all pass on numpy 2.5.5 and 1.26.4,
and real mistakes fail (a 90% CI instead of 95%, n off by 10%, kappa off by 0.05, c fitted on other points).
`tests/test_contract_mc_tolerance.py` keeps a quick version of that check in the suite.
"""
from __future__ import annotations

import json
import math
import pathlib
import platform
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPREAD = json.loads((ROOT / "tests/corpus/agreement/labels_needed_spread.json").read_text(encoding="utf-8"))
EXACT_NUMPY = tuple(SPREAD["exact_on_numpy"])
EXACT_PLATFORM = "darwin-arm64"   # QA's Mac, where the goldens were recorded and verified on numpy 2.2.6
K = 5.0
DEFAULT_SIMS = 200
FIT_MIN_N = 100   # c is fitted on grid points with n >= 100


def key(argv) -> str:
    return " ".join(str(a) for a in argv)


def platform_tag() -> str:
    return f"{sys.platform}-{platform.machine().lower()}"


def exact_numpy() -> bool:
    return np.__version__ in EXACT_NUMPY and platform_tag() == EXACT_PLATFORM


def simulated_fields(report: dict) -> dict:
    out = {"c": report.get("c"), "labels_needed": report.get("labels_needed")}
    for g in report.get("grid") or []:
        n = g["n"]
        out[f"grid[n={n}].median_width"] = g.get("median_width")
        lo, hi = g.get("iqr") or (None, None)
        out[f"grid[n={n}].iqr[0]"], out[f"grid[n={n}].iqr[1]"] = lo, hi
        out[f"grid[n={n}].undefined_kappa_share"] = g.get("undefined_kappa_share")
    return out


def _sims(argv) -> int:
    argv = [str(a) for a in argv]
    return int(argv[argv.index("--sims") + 1]) if "--sims" in argv else DEFAULT_SIMS


def band(argv, field: str) -> float:
    """How far a simulated field may move from its golden on another numpy."""
    sd = SPREAD["commands"][key(argv)][field]["sd"]
    floor = 0.0
    if field == "labels_needed":
        floor = 1.0
    elif field.endswith("undefined_kappa_share"):
        floor = 2.0 / _sims(argv)
    return max(K * math.sqrt(2.0) * sd, floor)


def mc_problems(got: dict, want: dict, argv) -> list[str]:
    """What's wrong with a labels-needed report against its golden (empty when it matches)."""
    if exact_numpy():
        return [f"$.{k}: {got.get(k)!r} != golden {v!r} (numpy {np.__version__} on {platform_tag()} must be bit-exact)"
                for k, v in want.items() if got.get(k) != v]
    problems = []
    for k in want:
        if k not in got:
            problems.append(f"$.{k} missing")
    for k in ("source", "target_width"):
        if k in want and got.get(k) != want[k]:
            problems.append(f"$.{k}: {got.get(k)!r} != golden {want[k]!r}")
    gn, wn = [g.get("n") for g in got.get("grid") or []], [g["n"] for g in want.get("grid") or []]
    if gn != wn:
        return problems + [f"grid n values {gn} != golden {wn}"]
    for gg, wg in zip(got["grid"], want["grid"]):
        missing = set(wg) - set(gg)
        if missing:
            problems.append(f"grid[n={wg['n']}] lost {sorted(missing)}")
    # derived numbers: exact, given the simulated widths
    fit = [g["median_width"] * math.sqrt(g["n"]) for g in got["grid"]
           if g["n"] >= FIT_MIN_N and not math.isnan(g["median_width"])]
    c = float(np.median(fit)) if fit else float("nan")
    if not (got.get("c") == c or (math.isnan(c) and got.get("c") is None)):
        problems.append(f"c {got.get('c')!r} isn't the median of median_width*sqrt(n) over n >= 100 ({c!r})")
    if got.get("c") is not None and got.get("target_width"):
        need = math.ceil((got["c"] / got["target_width"]) ** 2)
        if got.get("labels_needed") != need:
            problems.append(f"labels_needed {got.get('labels_needed')!r} != ceil((c/width)^2) = {need}")
    g, w = simulated_fields(got), simulated_fields(want)
    for gg in got["grid"]:
        lo, hi = gg["iqr"]
        if not (0 <= lo <= gg["median_width"] <= hi):
            problems.append(f"grid[n={gg['n']}]: iqr {gg['iqr']} doesn't hold median_width {gg['median_width']}")
    for field, wv in w.items():
        gv = g.get(field)
        if ".iqr[" in field and int(field.split("=")[1].split("]")[0]) < FIT_MIN_N:
            continue   # a quartile of CI widths at n < 100: heavy-tailed, and not used for c (checked above)
        if wv is None or gv is None:
            if gv != wv:
                problems.append(f"{field}: {gv!r} != golden {wv!r}")
            continue
        tol = band(argv, field)
        if abs(gv - wv) > tol:
            problems.append(f"{field}: {gv!r} is {abs(gv - wv):.4g} from golden {wv!r}; Monte Carlo band "
                            f"{tol:.4g} ({K:g} x sqrt(2) x seed sd, numpy {np.__version__} on {platform_tag()})")
    return problems
