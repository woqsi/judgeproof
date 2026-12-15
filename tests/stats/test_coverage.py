# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Coverage and lower-tail simulations for every gating interval (plan 4.6 as amended on woqsi/ops#8).

Gating intervals: kappa, weighted kappa, the alpha difference (judge-human minus human-human), and
recall/precision (gated on their lower bound with `gate_basis = lower`). A gate reads the LOWER bound,
so the number that matters is how often the lower bound sits above the true value (the gate would pass
a judge that is really worse). Acceptance: <= 5% at n >= 100 items and <= 3.5% at n >= 500, with
two-sided coverage reported next to it. Where a cell exceeds the limit, the tool must warn (plan 4.6),
so a cell passes when either the rate is within the limit or the report warned in >= 95% of datasets.

Monte Carlo allowance: the observed rate may exceed the limit by z standard errors. Quick: z = 2.5 on 250
datasets, which catches gross errors such as a CI on pairs instead of items, or at the wrong level.
Nightly: z = 2 on 400-2,000 datasets.

Simulated datasets go through judgeproof as groups, at most 20,000 items per run (the all-rows report
bootstraps every item at once, so one run per cell needed gigabytes); each run has its own data and
bootstrap seed. Confidence 0.95. The nightly cells use the default 2000 resamples; the quick cells use 1000
(25 draws per tail) to stay fast.
"""
from __future__ import annotations

import os
import pathlib
import zlib

import numpy as np
import pytest

from ..qa.agree import agree, write_csv
from . import sim

OUT = os.environ.get("JUDGEPROOF_STATS_OUT")


def _emit(lines):
    text = "\n".join(lines)
    print("\n" + text)
    if OUT:
        with pathlib.Path(OUT).open("a", encoding="utf-8") as f:
            f.write(text + "\n")


def _warned(rep, label=None):
    ws = rep.get("warnings") or []
    if label is None:
        return bool(ws)
    return any(label in w for w in ws)


def _ci(block, key="ci"):
    return None if block is None else block.get(key)


BATCH_ITEMS = 20_000    # items per judgeproof run: the all-rows report bootstraps every item at once


def run_cell(tmp_path, pop, n, sims, *, n_humans=1, weights=None, seed=0, reps=None):
    """`sims` datasets of `n` items, in batches of at most BATCH_ITEMS items per run (each batch its own data
    seed and bootstrap seed). Returns {interval name: Tally}."""
    flags = ["--group", "sim"]
    if n_humans > 1:
        for m in range(n_humans):
            flags += ["--human-col", f"ann_{m + 1}"]
    if weights:
        flags += ["--weights", weights, "--label-order", ",".join(pop.labels)]
    minority = pop.labels[-1] if pop.k == 2 else None
    t = {"kappa": sim.Tally(pop.true_kappa())}
    if weights:
        t[f"kappa_weighted ({weights})"] = sim.Tally(pop.true_kappa(weights))
    if minority:
        t[f"recall '{minority}'"] = sim.Tally(pop.true_recall(1))
        t[f"precision '{minority}'"] = sim.Tally(pop.true_precision(1))
    if n_humans > 1:
        t["alpha difference"] = sim.Tally(pop.true_alpha_difference(weights))
    per_batch = max(1, BATCH_ITEMS // n)
    for b, start in enumerate(range(0, sims, per_batch)):
        count = min(per_batch, sims - start)
        rng = np.random.default_rng([seed, b])
        header, rows = sim.dataset_rows(pop, rng, n, count, n_humans)
        path = write_csv(tmp_path / f"cell-{seed}-{b}.csv", header, rows)
        run = agree(path, *flags, "--seed", str(b), workdir=tmp_path, reps=reps)
        assert run.code == 0 and run.report, run.explain()
        groups = run.report.get("groups") or {}
        assert len(groups) == count, f"expected {count} groups under `groups`, got {len(groups)}"
        path.unlink()
        run.json_path.unlink()
        for g in sorted(groups):
            rep = groups[g]
            t["kappa"].add(_ci(rep.get("kappa")), _warned(rep))
            if weights:
                t[f"kappa_weighted ({weights})"].add(_ci(rep.get("kappa_weighted")), _warned(rep))
            if minority:
                pl = (rep.get("per_label") or {}).get(minority) or {}
                t[f"recall '{minority}'"].add(pl.get("recall_ci"), _warned(rep, minority))
                t[f"precision '{minority}'"].add(pl.get("precision_ci"), _warned(rep, minority))
            if n_humans > 1:
                hb = rep.get("human_baseline") or {}
                t["alpha difference"].add(_ci(hb.get("alpha_difference")), _warned(rep))
    return t


def judge_cell(name, n, tallies, z):
    """Lines for the table, and the failures (rate over limit + allowance, and not warned)."""
    lines, failures = [], []
    lim = sim.limit_for(n)
    for what, tally in tallies.items():
        label = f"{name} n={n} {what}"
        lines.append(tally.row(label))
        if lim is None:
            continue
        ok_rate = tally.lower_rate <= sim.allowed(lim, tally.n, z)
        ok_warn = tally.warned >= 0.95 * tally.n
        if not (ok_rate or ok_warn):
            failures.append(f"{label}: lower-tail {tally.lower_rate:.2%} > limit {lim:.1%} "
                            f"(+{z} SE = {sim.allowed(lim, tally.n, z):.2%}), and the tool warned in only "
                            f"{tally.warned}/{tally.n} datasets")
    return lines, failures


QUICK = [
    ("binary m=0.3 judge 0.85", sim.binary(0.3, 0.85), 100, {}),
    ("binary m=0.15 judge 0.9", sim.binary(0.15, 0.9), 200, {}),
    ("1-5 quadratic judge 0.6", sim.ordinal(0.6), 200, {"weights": "quadratic"}),
    ("2 humans, binary m=0.3", sim.binary(0.3, 0.85, human_acc=0.85), 200, {"n_humans": 2}),
    # Round 3: labelers who always agree make each item count once, not m times. Wilson on pairs treats
    # the 3 copies as independent, so the recall lower bound sat above the truth 16% of the time.
    ("3 identical labelers, binary m=0.3 judge 0.95", sim.binary(0.3, 0.95), 100, {"n_humans": 3}),
]


@pytest.mark.parametrize("name,pop,n,kw", QUICK, ids=[q[0] for q in QUICK])
def test_lower_tail_quick(tmp_path, name, pop, n, kw):
    tallies = run_cell(tmp_path, pop, n, 250, seed=zlib.crc32(name.encode()) % 1000, reps=1000, **kw)
    lines, failures = judge_cell(name, n, tallies, z=2.5)
    _emit(lines)
    assert not failures, "\n".join(failures)


def _grid():
    cells = []
    for m in (0.05, 0.15, 0.3, 0.5):
        for acc in (0.7, 0.85, 0.95):
            for n in (50, 100, 200, 500, 1000, 2000):
                cells.append((f"binary m={m} judge {acc}", sim.binary(m, acc), n, {}))
    for acc in (0.4, 0.6, 0.8):
        for w in ("linear", "quadratic"):
            for n in (100, 500):
                cells.append((f"1-5 {w} judge {acc}", sim.ordinal(acc), n, {"weights": w}))
    for m in (0.1, 0.3):
        for jacc in (0.7, 0.85):
            for n in (100, 200, 500):
                cells.append((f"2 humans (0.85), binary m={m} judge {jacc}",
                              sim.binary(m, jacc, human_acc=0.85), n, {"n_humans": 2}))
    for n in (100, 500):
        cells.append(("2 humans, 1-5 quadratic judge 0.6", sim.ordinal(0.6, human_acc=0.7), n,
                      {"n_humans": 2, "weights": "quadratic"}))
    for n in (100, 300, 1000):
        cells.append(("3 identical labelers, binary m=0.3 judge 0.95", sim.binary(0.3, 0.95), n, {"n_humans": 3}))
    return cells


GRID = _grid()


@pytest.mark.slow
@pytest.mark.parametrize("name,pop,n,kw", GRID, ids=[f"{c[0]} n={c[2]}" for c in GRID])
def test_lower_tail_nightly(tmp_path, name, pop, n, kw):
    sims = 2000 if n <= 200 else 1000 if n <= 500 else 400
    tallies = run_cell(tmp_path, pop, n, sims, seed=(zlib.crc32(name.encode()) + n) % 10_000, **kw)
    lines, failures = judge_cell(name, n, tallies, z=2.0)
    _emit(lines)
    if n < 100:
        # Below 100 items there is no rate limit, but the tool must say the CI is wide (contract 2.2 rule:
        # the n_items < 100 warning, in every format).
        assert tallies["kappa"].warned == tallies["kappa"].n, f"{name} n={n}: no small-sample warning"
    assert not failures, "\n".join(failures)
