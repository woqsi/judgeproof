# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Does your pairwise judge change its mind when the answers swap places?

Run your pairwise judge twice on each item, once with answer A shown first and
once with answer B shown first, and record which answer it picked each time,
by name (A, B or tie), not by position:

    id,verdict_ab,verdict_ba
    q1,A,A        <- consistent
    q2,A,B        <- flipped: it picked whichever answer came first
    q3,tie,A

It prints the flip rate (share of items whose verdict changed) with a 95%
bootstrap CI, and the first-position rate: of all non-tie verdicts, how often
the judge picked the answer shown first (50% means no preference). With
--max-flip-rate it exits 1 when the flip rate is above the threshold.

On MT-Bench, GPT-4's verdict changed on 15.8% of 2,400 items when the answers
were swapped (examples/mt-bench).
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

from .agreement import InputError, tail_warning
from .settings import POSITION_BIAS_KEYS, SettingsError, layered, load_tables


def read_swaps(path, id_col="id", ab_col="verdict_ab", ba_col="verdict_ba"):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {id_col, ab_col, ba_col} - set(reader.fieldnames or [])
        if missing:
            raise InputError(f"missing column(s): {', '.join(sorted(missing))}")
        rows, skipped = [], 0
        for r in reader:
            ab, ba = (r[ab_col] or "").strip(), (r[ba_col] or "").strip()
            if not ab or not ba:
                skipped += 1
                continue
            rows.append((r[id_col], ab, ba))
    if not rows:
        raise InputError("no rows with both verdicts")
    return rows, skipped


def analyse(rows, a="A", b="B", reps=2000, seed=0) -> dict:
    """rows: (id, verdict with A first, verdict with B first)."""
    n = len(rows)
    flips = np.array([ab != ba for _, ab, ba in rows], dtype=float)
    # per item: how many non-tie verdicts picked the first-shown answer, out of how many
    first = np.array([(ab == a) + (ba == b) for _, ab, ba in rows], dtype=float)
    decided = np.array([(ab in (a, b)) + (ba in (a, b)) for _, ab, ba in rows], dtype=float)
    full_flips = int(sum(1 for _, ab, ba in rows if {ab, ba} == {a, b}))
    other = sorted({v for _, ab, ba in rows for v in (ab, ba)} - {a, b})

    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1 / n), size=reps)
    # numpy 2 on macOS arm64 (Accelerate) can raise spurious floating-point flags inside these
    # integer-valued matmuls; the results are exact, so silence them.
    with np.errstate(all="ignore"):
        boot_flip = (w @ flips) / n
        boot_first = (w @ first) / (w @ decided)

    def ci(samples):
        ok = samples[~np.isnan(samples)]
        return [float(x) for x in np.percentile(ok, [2.5, 97.5])] if len(ok) else [float("nan")] * 2

    first_rate = float(first.sum() / decided.sum()) if decided.sum() else float("nan")
    warnings = []
    if n < 100:
        warnings.append(f"only {n} items: expect a wide CI")
    if not decided.sum():
        warnings.append(f"no verdict was {a!r} or {b!r}; pass --a-label/--b-label if your labels differ")
    return {
        "n_items": n,
        "flip_rate": {"value": float(flips.mean()), "ci95": ci(boot_flip), "count": int(flips.sum())},
        "full_flips": full_flips,
        "first_position_rate": {"value": first_rate, "ci95": ci(boot_first), "decided_verdicts": int(decided.sum())},
        "other_labels": other,
        "warnings": warnings,
    }


def resolve(args):
    """Settings for one run: flag > file ([position_bias]) > default."""
    tables, where = load_tables(["position_bias"], getattr(args, "config", None))
    flags = {key: (getattr(args, key, None), "--" + key.replace("_", "-")) for key in POSITION_BIAS_KEYS}
    s, _ = layered("position_bias", tables, where, flags)
    return s, where


def run(args) -> int:
    try:
        s, where = resolve(args)
        for key, value in s.items():
            setattr(args, key, value)
        rows, skipped = read_swaps(args.csv, args.id_col, args.ab_col, args.ba_col)
    except (OSError, InputError, SettingsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if where:
        print(f"settings: {where}")
    if skipped:
        print(f"skipped {skipped} row(s) with a missing verdict")
    r = analyse(rows, args.a_label, args.b_label, args.reps, args.seed)
    f, p = r["flip_rate"], r["first_position_rate"]
    print(f"items: {r['n_items']}")
    print(f"verdict changed when the answers swapped: {f['count']} of {r['n_items']} = {f['value']:.1%}"
          f"  (95% CI {f['ci95'][0]:.1%} to {f['ci95'][1]:.1%})")
    print(f"  of which {args.a_label} <-> {args.b_label} outright: {r['full_flips']}"
          + (f"; the rest involve {', '.join(map(repr, r['other_labels']))}" if r["other_labels"] else ""))
    if p["decided_verdicts"]:
        print(f"picked the answer shown first: {p['value']:.1%} of {p['decided_verdicts']} non-tie verdicts"
              f"  (95% CI {p['ci95'][0]:.1%} to {p['ci95'][1]:.1%}; 50% = no preference)")
    note = tail_warning(args.reps)
    if note:
        r["warnings"].append(note)
    for msg in r["warnings"]:
        print(f"warning: {msg}")
    failures = []
    if args.max_flip_rate is not None and f["value"] > args.max_flip_rate:
        failures.append(f"flip rate {f['value']:.1%} is above --max-flip-rate {args.max_flip_rate:.1%}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(r, gate={"failures": failures}), fh, indent=2)
        print(f"wrote {args.json}")
    if args.max_flip_rate is not None:
        print("\ngate:")
        for msg in failures:
            print(f"  [FAIL] {msg}")
        if failures:
            print("  BLOCK: exit 1")
            return 1
        print("  OK: flip rate within threshold")
    return 0
