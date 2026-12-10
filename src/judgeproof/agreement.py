# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Check your LLM judge against human labels.

Give it a CSV with one row per labeled example:

    id,human,judge
    t-001,pass,pass
    t-002,fail,pass
    ...

Labels can be any strings (pass/fail, 1-5, good/bad/unsure). Rows that share
an id (for example two people labeled the same example) are kept together
when resampling. Add a column such as "category" and pass --group category
to get the same report per group.

It prints: n, raw agreement, Cohen's kappa with a 95% bootstrap CI, the
confusion matrix, precision and recall per label, and what a judge that always
gives the most common human label would score.

With --min-kappa or --min-recall it becomes a gate: it exits 1 when the
judge misses a threshold, so CI stops before the judge's scores are used.
Thresholds are checked on the "all rows" report.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter

import numpy as np


def kappa(cm):
    """Cohen's kappa from confusion matrices (rows: human, columns: judge).
    Works on one matrix or a stack of them. NaN when undefined (both sides
    used a single label)."""
    cm = np.asarray(cm, dtype=float)
    n = cm.sum(axis=(-2, -1))
    p_obs = np.trace(cm, axis1=-2, axis2=-1) / n
    p_chance = (cm.sum(axis=-1) * cm.sum(axis=-2)).sum(axis=-1) / n**2
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (p_obs - p_chance) / (1 - p_chance)
    return np.where(np.isclose(p_chance, 1), np.nan, k)


def agreement(cm):
    return np.trace(cm, axis1=-2, axis2=-1) / cm.sum(axis=(-2, -1))


def report(rows, labels, reps=2000, seed=0):
    """rows: list of (id, human, judge). Returns a dict of metrics."""
    ix = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    ids = sorted({r[0] for r in rows})
    pos = {i: n for n, i in enumerate(ids)}
    # One small confusion matrix per id, so the bootstrap resamples ids.
    tables = np.zeros((len(ids), k, k))
    for i, h, j in rows:
        tables[pos[i], ix[h], ix[j]] += 1
    cm = tables.sum(axis=0)
    n_ids = len(ids)

    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_ids, np.full(n_ids, 1 / n_ids), size=reps)
    # numpy 2 on macOS arm64 (Accelerate) can raise spurious floating-point
    # flags inside an integer-valued matmul; the result is exact, so silence them.
    with np.errstate(all="ignore"):
        boot = (w @ tables.reshape(n_ids, -1)).reshape(reps, k, k)

    def ci(point, samples):
        ok = samples[~np.isnan(samples)]
        lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
        return {"value": float(point), "ci95": [float(lo), float(hi)]}

    per_label = {}
    for lab, i in ix.items():
        col, row = cm[:, i].sum(), cm[i, :].sum()
        per_label[lab] = {
            "human_count": int(row), "judge_count": int(col),
            "precision": float(cm[i, i] / col) if col else None,
            "recall": float(cm[i, i] / row) if row else None,
        }
    top = int(np.argmax(cm.sum(axis=1)))
    warnings = []
    if len(rows) < 100:
        warnings.append(f"only {len(rows)} labeled rows: expect a wide CI on kappa")
    for lab, s in per_label.items():
        if s["human_count"] and s["human_count"] < 10:
            warnings.append(f"only {s['human_count']} human '{lab}' labels: its recall is very uncertain")
    disagreements = int(cm.sum() - np.trace(cm))
    if disagreements == 0:
        warnings.append(
            "no disagreements at all, so the bootstrap CI collapses to a point; "
            f"the true disagreement rate could still be up to about {min(1, 3 / len(rows)):.0%} (rule of three)")
    if np.isnan(kappa(cm)):
        warnings.append("kappa is undefined: human and judge each used only one label")
    return {
        "n_rows": len(rows),
        "n_ids": n_ids,
        "labels": labels,
        "agreement": ci(agreement(cm), agreement(boot)),
        "kappa": ci(kappa(cm), kappa(boot)),
        "confusion_rows_human_cols_judge": cm.astype(int).tolist(),
        "per_label": per_label,
        "always_majority_baseline": {
            "label": labels[top],
            "agreement": float(cm[top].sum() / cm.sum()),
            "kappa": 0.0,
        },
        "warnings": warnings,
    }


def print_report(name, r):
    print(f"\n== {name} ==")
    print(f"rows: {r['n_rows']}  (distinct ids: {r['n_ids']})")
    a, k = r["agreement"], r["kappa"]
    print(f"agreement: {a['value']:.1%}  (95% CI {a['ci95'][0]:.1%} to {a['ci95'][1]:.1%})")
    if np.isnan(k["value"]):
        print("Cohen's kappa: undefined (see warnings)")
    else:
        print(f"Cohen's kappa: {k['value']:.3f}  (95% CI {k['ci95'][0]:.3f} to {k['ci95'][1]:.3f})")
    b = r["always_majority_baseline"]
    print(f"a judge that always says '{b['label']}': agreement {b['agreement']:.1%}, kappa 0")
    labels = r["labels"]
    w = max(8, *(len(lab) for lab in labels)) + 2
    print("\nconfusion matrix (rows: human, columns: judge)")
    print(" " * w + "".join(f"{lab:>{w}}" for lab in labels))
    for lab, row in zip(labels, r["confusion_rows_human_cols_judge"]):
        print(f"{lab:>{w}}" + "".join(f"{c:>{w}}" for c in row))
    print("\nper label: precision = when the judge says it, how often the human agrees;")
    print("           recall    = when the human says it, how often the judge agrees")
    for lab, s in r["per_label"].items():
        p = "n/a" if s["precision"] is None else f"{s['precision']:.1%}"
        rc = "n/a" if s["recall"] is None else f"{s['recall']:.1%}"
        print(f"  {lab:>{w}}  precision {p:>6}  recall {rc:>6}  (human {s['human_count']}, judge {s['judge_count']})")
    for msg in r["warnings"]:
        print(f"warning: {msg}")


class InputError(Exception):
    pass


def read_labels(path, group=None, human="human", judge="judge", id_col="id"):
    """Read (id, human, judge, group) rows. Rows with an empty label are skipped."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        need = {id_col, human, judge} | ({group} if group else set())
        missing = need - set(reader.fieldnames or [])
        if missing:
            raise InputError(f"missing column(s): {', '.join(sorted(missing))}")
        rows, skipped = [], 0
        for r in reader:
            h, j = (r[human] or "").strip(), (r[judge] or "").strip()
            if not h or not j:
                skipped += 1
                continue
            rows.append((r[id_col], h, j, r[group] if group else None))
    if not rows:
        raise InputError("no rows with both a human and a judge label")
    return rows, skipped


def label_order(rows):
    counts = Counter(lab for r in rows for lab in r[1:3])
    return sorted(counts, key=lambda lab: (-counts[lab], lab))


def gate(r, min_kappa=None, min_recall=None):
    """Threshold failures for one report, as readable strings."""
    failures = []
    if min_kappa is not None:
        lo = r["kappa"]["ci95"][0]
        if np.isnan(r["kappa"]["value"]) or np.isnan(lo) or lo < min_kappa:
            shown = "undefined" if np.isnan(lo) else f"{lo:.3f}"
            failures.append(f"kappa CI lower bound {shown} is below --min-kappa {min_kappa}")
    for spec in min_recall or []:
        label, _, value = spec.rpartition("=")
        if not label:
            raise InputError(f"--min-recall expects LABEL=VALUE, got {spec!r}")
        s = r["per_label"].get(label)
        if s is None:
            raise InputError(f"--min-recall: label {label!r} not in the data (labels: {', '.join(r['labels'])})")
        if s["recall"] is None or s["recall"] < float(value):
            got = "n/a" if s["recall"] is None else f"{s['recall']:.1%}"
            failures.append(f"recall on '{label}' is {got}, below --min-recall {float(value):.1%}")
    return failures


def run(args) -> int:
    try:
        rows, skipped = read_labels(args.csv, args.group, args.human_col, args.judge_col, args.id_col)
    except (OSError, InputError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if skipped:
        print(f"skipped {skipped} row(s) with an empty human or judge label")
    labels = label_order(rows)
    out = {"all": report([r[:3] for r in rows], labels, args.reps, args.seed)}
    all_rows = out["all"]  # the gate and the JSON's "all" read this, even if a group is named "all"
    print_report("all rows", out["all"])
    if args.group:
        for g in sorted({r[3] for r in rows}):
            sub = [r[:3] for r in rows if r[3] == g]
            r = report(sub, labels, args.reps, args.seed)
            print_report(f"{args.group} = {g}", r)
            if g in ("all", "gate"):
                if args.json:
                    print(f"warning: group '{g}' isn't written to the JSON's top level; it would replace the "
                          f"{'all-rows report' if g == 'all' else 'gate result'}")
                continue
            out[g] = r
    try:
        failures = gate(all_rows, args.min_kappa, args.min_recall)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(dict(out, gate={"failures": failures}), f, indent=2)
        print(f"\nwrote {args.json}")
    if args.min_kappa is not None or args.min_recall:
        print("\ngate:")
        for msg in failures:
            print(f"  [FAIL] {msg}")
        if failures:
            print(f"  BLOCK: {len(failures)} threshold(s) missed; exit 1")
            return 1
        print("  OK: all thresholds met")
    return 0
