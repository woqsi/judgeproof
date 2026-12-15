# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Check your LLM judge against human labels.

Give it a CSV with one row per labeled example:

    id,human,judge
    t-001,pass,pass
    t-002,fail,pass
    ...

Labels can be any strings (pass/fail, 1-5, good/bad/unsure). Several people
can label the same item: give one human column per labeler (--human-col a
--human-col b, "wide"), or one row per (item, labeler) with the id repeated
("long"; add --rater-col to catch duplicate rows). Rows that share an id are
kept together when resampling. Add a column such as "category" and pass
--group category to get the same report per group.

It prints: n, raw agreement, Cohen's kappa with a bootstrap CI (95% unless
--confidence says otherwise), weighted kappa for ordered labels (--weights),
the confusion matrix, precision and recall per label, and what a judge that
always gives the most common human label would score.

Gates exit 1 when the judge misses a threshold, so CI stops before the
judge's scores are used: --min-kappa, --min-weighted-kappa, --min-recall,
--min-precision, --min-items, and --baseline REPORT.json with
--max-kappa-drop / --max-recall-drop against a saved report. Gates are
checked on the "all rows" report. Every setting can also live in
judgeproof.toml ([labels] and [agreement] tables); see
https://github.com/woqsi/judgeproof/blob/main/docs/settings.md
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from statistics import NormalDist

import numpy as np

from . import __version__
from . import alpha as alpha_mod
from .labels import InputError, LabelMatcher, is_numeric, numeric_twins
from .labels import read as read_dataset
from .settings import AGREEMENT_KEYS, LABELS_KEYS, SettingsError, load_tables

__all__ = ["InputError", "agreement", "kappa", "weighted_kappa", "label_order", "read_labels", "report", "run"]

SCHEMA_VERSION = "1"
RANDOM_SAMPLE_MIN = 30   # single-labeled items needed before they are compared with the double-labeled ones
# Top-level keys of the JSON report. A group with one of these names is
# written under "groups" only.
REPORT_KEYS = ("schema_version", "tool", "judgeproof_version", "passed", "settings", "dataset",
               "all", "groups", "gate", "baseline")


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


def disagreement_weights(positions, weights: str) -> np.ndarray:
    """k x k disagreement weights from label positions: |i-j| or (i-j)^2,
    scaled to a maximum of 1 (weighted kappa doesn't change with the scale)."""
    p = np.asarray(positions, dtype=float)
    d = np.abs(p[:, None] - p[None, :])
    v = d if weights == "linear" else d**2
    top = v.max()
    return v / top if top > 0 else v


def weighted_kappa(cm, v):
    """Weighted kappa, 1 - observed / expected weighted disagreement, with
    chance from each side's own marginals (Cohen). NaN when the expected
    disagreement is 0. One matrix or a stack."""
    cm = np.asarray(cm, dtype=float)
    n = cm.sum(axis=(-2, -1))
    obs = (cm * v).sum(axis=(-2, -1)) / n
    exp = (cm.sum(axis=-1)[..., :, None] * cm.sum(axis=-2)[..., None, :] * v).sum(axis=(-2, -1)) / n**2
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 1 - obs / exp
    return np.where(np.isclose(exp, 0, atol=1e-12), np.nan, k)


def agreement(cm):
    """Raw agreement. NaN (no warning) for an empty matrix, e.g. a resample
    that drew none of a subset's items."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.trace(cm, axis1=-2, axis2=-1) / cm.sum(axis=(-2, -1))


def _num(x):
    """A float, or None when undefined (never NaN in a report)."""
    x = float(x)
    return None if math.isnan(x) else x


def _interval(samples, lo_pct, hi_pct):
    """Percentile interval. Undefined resamples (NaN) are left out, unless
    there are more of them than the lower tail holds ((100 - span) / 2 %):
    then the tail's end is itself undefined and the interval is [None, None],
    so a gate on it fails instead of reading [1.0, 1.0] off the resamples that
    happened to be defined."""
    bad = np.isnan(samples)
    if bad.all() or bad.mean() > lo_pct / 100 + 1e-12:
        return [None, None]
    lo, hi = np.percentile(samples[~bad], [lo_pct, hi_pct])
    return [_num(lo), _num(hi)]


def wilson(successes, n, confidence):
    """Wilson score interval for a proportion (two-sided, at `confidence`)."""
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def _proportion_ci(samples, successes, n, confidence, n_items=None):
    """Recall or precision interval: the wider of the item bootstrap and the
    Wilson score interval on the label's own count, end by end.

    The percentile bootstrap of a proportion near 1 piles up at 1.0, so its
    lower end sits too high for a rare, well-caught label (QA measured the
    lower end above the truth up to 47% of the time at 100 items). Wilson
    gets the boundary right but treats every pair as independent; the
    bootstrap keeps items with several labels together. Taking the lower of
    the two lower ends (and the higher of the upper ends) keeps both.
    An interval the bootstrap leaves undefined stays undefined."""
    lo_pct, hi_pct = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    boot = _interval(samples, lo_pct, hi_pct)
    if boot[0] is None:
        return boot
    # Wilson counts independent draws. When items carry several human labels,
    # an item's pairs are not independent (a panel of labelers who agree moves
    # together), so Wilson uses the number of items behind the label as the
    # sample size, with the same proportion. One label per item: n_items == n.
    m = float(n if n_items is None else min(n, n_items))
    w_lo, w_hi = wilson(successes / n * m, m, confidence)
    return [min(boot[0], w_lo), max(boot[1], w_hi)]


def report(rows, labels, reps=2000, seed=0, confidence=0.95, positions=None, weights="none", human_baseline=False):
    """rows: list of (id, human, judge). Returns a dict of metrics.

    The bootstrap resamples ids. `w` is drawn once, first; every measure
    reuses it, so `ci95` doesn't depend on which measures are asked for."""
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
    # numpy 2 on macOS arm64 (Accelerate) can raise spurious floating-point flags inside these
    # integer-valued matmuls; the results are exact, so silence them.
    with np.errstate(all="ignore"):
        boot = (w @ tables.reshape(n_ids, -1)).reshape(reps, k, k)

    lo_pct, hi_pct = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100

    def ci(point, samples):
        # ci95 uses 2.5 and 97.5 written literally: (1 - 0.95) / 2 * 100 is
        # 2.500000000000002, which moves the endpoint in the last digits.
        ci95 = _interval(samples, 2.5, 97.5)
        level = list(ci95) if confidence == 0.95 else _interval(samples, lo_pct, hi_pct)
        return {"value": _num(point), "ci95": ci95, "ci": level}

    with np.errstate(divide="ignore", invalid="ignore"):
        diag = np.diagonal(boot, axis1=1, axis2=2)
        recall_boot = diag / boot.sum(axis=2)
        precision_boot = diag / boot.sum(axis=1)
    per_label = {}
    for lab, i in ix.items():
        col, row = cm[:, i].sum(), cm[i, :].sum()
        per_label[lab] = {
            "human_count": int(row), "judge_count": int(col),
            "precision": float(cm[i, i] / col) if col else None,
            "recall": float(cm[i, i] / row) if row else None,
            "precision_ci": _proportion_ci(precision_boot[:, i], cm[i, i], col, confidence,
                                           int((tables[:, :, i].sum(axis=1) > 0).sum())) if col else None,
            "recall_ci": _proportion_ci(recall_boot[:, i], cm[i, i], row, confidence,
                                        int((tables[:, i, :].sum(axis=1) > 0).sum())) if row else None,
        }
    top = int(np.argmax(cm.sum(axis=1)))
    warnings = []
    if len(rows) < 100:
        warnings.append(f"only {len(rows)} labeled rows: expect a wide CI on kappa")
    elif n_ids < 100:
        warnings.append(f"only {n_ids} labeled items ({len(rows)} human labels): expect a wide CI on kappa")
    for lab, s in per_label.items():
        if s["human_count"] and s["human_count"] < 10:
            warnings.append(f"only {s['human_count']} human '{lab}' labels: its recall is very uncertain")
    disagreements = int(cm.sum() - np.trace(cm))
    if disagreements == 0:
        # The rule of three bounds the rate after 0 events in n independent tries; the tries are
        # items, not pairs. At 50% or more the bound says nothing, so say that instead of a number.
        if 3 / n_ids >= 0.5:
            warnings.append(f"no disagreements at all, but only {n_ids} labeled items: that says almost nothing "
                            "about how often the judge and your humans would disagree on more data")
        else:
            warnings.append(
                "no disagreements at all, so the bootstrap CI collapses to a point; "
                f"the true disagreement rate could still be up to about {3 / n_ids:.0%} (rule of three)")
    if np.isnan(kappa(cm)):
        warnings.append("kappa is undefined: human and judge each used only one label")
    kw = None
    if weights != "none":
        v = disagreement_weights(positions, weights)
        kw = dict(ci(weighted_kappa(cm, v), weighted_kappa(boot, v)), weights=weights)
        if kw["value"] is None:
            warnings.append(f"weighted kappa ({weights}) is undefined: human and judge used a single "
                            "position on the scale")
        elif kw["value"] >= 0.8 and n_ids < 200:
            warnings.append("with fewer than 200 items and weighted kappa above 0.8, the lower end of its CI is "
                            "optimistic: it misses the true value about 7% of the time, not 2.5%")
    return {
        "n_rows": len(rows),
        "n_ids": n_ids,
        "labels": labels,
        "agreement": ci(agreement(cm), agreement(boot)),
        "kappa": ci(kappa(cm), kappa(boot)),
        "kappa_weighted": kw,
        "confusion_rows_human_cols_judge": cm.astype(int).tolist(),
        "per_label": per_label,
        "always_majority_baseline": {
            "label": labels[top],
            "agreement": float(cm[top].sum() / cm.sum()),
            "kappa": 0.0,
        },
        "human_baseline": _human_baseline(rows, ids, labels, tables, w, confidence, positions, weights, warnings)
        if human_baseline else None,
        "warnings": warnings,
    }


def _human_baseline(rows, ids, labels, tables, w, confidence, positions, weights, warnings):
    """Human-vs-human baseline on the items with 2+ human labels, resampled
    with the overlap items' columns of the headline weights `w`."""
    humans, judge = {}, {}
    for i, h, j in rows:
        humans.setdefault(i, []).append(h)
        judge[i] = j
    overlap = [n for n, i in enumerate(ids) if len(humans[i]) > 1]
    if len(overlap) < 2:
        return None
    hb = alpha_mod.baseline([(humans[ids[n]], judge[ids[n]]) for n in overlap], labels, w[:, overlap], confidence,
                            weights, positions)
    a = hb["alpha_human_human"]["value"]
    if a is not None and a < alpha_mod.TENTATIVE:
        warnings.append(f"your labelers disagree with each other (human-human alpha {a:.3f}, below "
                        f"{alpha_mod.TENTATIVE}); fix the labeling guide before trusting any judge number")
    if len(overlap) < alpha_mod.OVERLAP_FLOOR:
        warnings.append(f"only {len(overlap)} double-labeled items: expect a wide CI on the human baseline")
    in_overlap = set(overlap)
    rest = [n for n in range(len(ids)) if n not in in_overlap]
    # Overlap vs the rest: only when both groups are big enough for their CIs
    # to mean something; a handful of single-labeled items that all agree
    # gives a point "interval" that can't overlap anything.
    if len(rest) >= RANDOM_SAMPLE_MIN:
        found = []
        for part in (overlap, rest):
            sub = tables[part]
            point = float(agreement(sub.sum(axis=0)))
            k = len(labels)
            with np.errstate(all="ignore"):     # see the bootstrap matmul in report()
                boot = agreement((w[:, part] @ sub.reshape(len(part), -1)).reshape(-1, k, k))
            pairs = float(sub.sum())
            # Wider of the bootstrap and Wilson on the group's items, as for
            # recall: a group where every pair agrees still gets a real interval.
            found.append((point, _proportion_ci(boot, point * pairs, pairs, confidence, len(part))))
        (p1, c1), (p2, c2) = found
        if None not in c1 + c2 and (c1[1] < c2[0] or c2[1] < c1[0]):
            warnings.append(f"your double-labeled items may not be a random sample: the judge agrees with the humans "
                            f"{p1:.1%} of the time on them and {p2:.1%} on the other items")
    return hb


TAIL_WARN = 50     # resamples per CI tail below which the ends move from seed to seed (docs/settings.md, reps)
TAIL_ERROR = 10    # below this the "lower bound" is just the most extreme draw


def tail_warning(reps: int, confidence: float | None = None) -> str | None:
    """The few-resamples warning, shared by `agreement` and `position-bias`.
    `confidence` None means a fixed 95% CI (position-bias), not shown in the text.
    The tail count is rounded down: 49.975 resamples is "49", never "50"."""
    c = 0.95 if confidence is None else confidence
    tail = reps * (1 - c) / 2
    if tail + 1e-9 >= TAIL_WARN:
        return None
    k = math.floor(tail + 1e-9)
    need = math.ceil(2 * TAIL_WARN / (1 - c) - 1e-9)
    where = f"reps {reps}" if confidence is None else f"reps {reps}, confidence {c:g}"
    msg = f"only {k} resamples in each tail of the CI ({where}): its ends move from seed to seed; use at least {need} reps"
    if confidence is None and tail + 1e-9 < TAIL_ERROR:
        msg += (f"; from judgeproof 0.4.0, fewer than {math.ceil(2 * TAIL_ERROR / (1 - c) - 1e-9)} reps "
                "will be an error, as it is for agreement")
    return msg


def _pct(confidence) -> str:
    return f"{confidence * 100:g}%"


def _ci_text(ci, fmt):
    if ci is None or ci[0] is None:
        return "CI undefined"
    return f"CI {ci[0]:{fmt}} to {ci[1]:{fmt}}"


def print_report(name, r, confidence=0.95):
    print(f"\n== {name} ==")
    print(f"rows: {r['n_rows']}  (distinct ids: {r['n_ids']})")
    a, k = r["agreement"], r["kappa"]
    level = _pct(confidence)
    print(f"agreement: {a['value']:.1%}  ({level} {_ci_text(a['ci'], '.1%')})")
    if k["value"] is None:
        print("Cohen's kappa: undefined (see warnings)")
    else:
        print(f"Cohen's kappa: {k['value']:.3f}  ({level} {_ci_text(k['ci'], '.3f')})")
    kw = r.get("kappa_weighted")
    if kw is not None:
        if kw["value"] is None:
            print(f"weighted kappa ({kw['weights']}): undefined (see warnings)")
        else:
            print(f"weighted kappa ({kw['weights']}): {kw['value']:.3f}  ({level} {_ci_text(kw['ci'], '.3f')})")
    hb = r.get("human_baseline")
    if hb is not None:
        def est(e, fmt):
            v = "undefined" if e["value"] is None else f"{e['value']:{fmt}}"
            return f"{v}  ({level} {_ci_text(e['ci'], fmt)})"
        print(f"human baseline ({hb['n_items_overlap']} items with 2+ human labels, {hb['metric']} alpha):")
        print(f"  humans with each other: alpha {est(hb['alpha_human_human'], '.3f')}, "
              f"agreement {hb['agreement_human_human']['value']:.1%}")
        print(f"  judge with the humans:  alpha {est(hb['alpha_judge_human'], '.3f')}, "
              f"agreement {hb['agreement_judge_human']['value']:.1%}")
        print(f"  difference (judge - humans): {est(hb['alpha_difference'], '+.3f')}")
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


def read_labels(path, group=None, human="human", judge="judge", id_col="id"):
    """0.2.0 reader, kept for `labels-needed --pilot`: (id, human, judge, group)
    rows. Rows with an empty label are skipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:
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
    """0.2.0 order: most frequent label first (human and judge together), ties
    in plain string order."""
    counts = Counter(lab for r in rows for lab in r[1:3])
    return sorted(counts, key=lambda lab: (-counts[lab], lab))


# ---------------------------------------------------------------------------
# Settings: flag > file > built-in default.

_FLAGS = {  # setting -> (args attribute, flag as the user types it)
    "id_col": ("id_col", "--id-col"), "human_cols": ("human_col", "--human-col"),
    "judge_col": ("judge_col", "--judge-col"), "rater_col": ("rater_col", "--rater-col"),
    "confidence": ("confidence", "--confidence"), "reps": ("reps", "--reps"), "seed": ("seed", "--seed"),
    "weights": ("weights", "--weights"), "min_kappa": ("min_kappa", "--min-kappa"),
    "min_weighted_kappa": ("min_weighted_kappa", "--min-weighted-kappa"),
    "min_items": ("min_items", "--min-items"), "within_humans": ("within_humans", "--within-humans"),
    "gate_basis": ("gate_basis", "--gate-basis"), "baseline": ("baseline", "--baseline"),
    "max_kappa_drop": ("max_kappa_drop", "--max-kappa-drop"),
    "max_recall_drop": ("max_recall_drop", "--max-recall-drop"),
    "baseline_data": ("baseline_data", "--baseline-data"),
}


def _parse_label_value(spec, flag):
    label, eq, value = spec.rpartition("=")
    if not eq or not label.strip():
        raise SettingsError(f"{flag} expects LABEL=VALUE, got {spec!r}")
    try:
        v = float(value)
    except ValueError:
        raise SettingsError(f"{flag} {spec!r}: {value!r} is not a number") from None
    if not math.isfinite(v) or not 0 <= v <= 1:
        raise SettingsError(f"{flag} {spec!r}: the value must be between 0 and 1 (a share: 0.8, not 80)")
    return label, v


def resolve_settings(args) -> tuple[dict, dict, str | None]:
    """(settings, origin, file) for one `agreement` run. min_recall and
    min_precision come back as lists of (label, value, origin), unresolved."""
    tables, where = load_tables(["labels", "agreement"], getattr(args, "config", None))
    s, origin = {}, {}
    for keys, table in ((LABELS_KEYS, "labels"), (AGREEMENT_KEYS, "agreement")):
        for key, (default, check) in keys.items():
            s[key] = default
            origin[key] = "default"
            if key in tables[table]:
                s[key] = tables[table][key]
                origin[key] = f"{where} [{table}]"
            attr, flag = _FLAGS.get(key, (None, None))
            value = getattr(args, attr, None) if attr else None
            if value is not None:
                s[key] = check(value, flag)
                origin[key] = flag
    if getattr(args, "ignore_case", None) is not None:
        s["case_sensitive"] = not args.ignore_case
        origin["case_sensitive"] = "--ignore-case" if args.ignore_case else "--no-ignore-case"
    if getattr(args, "label_order", None) is not None:
        order = [x for x in args.label_order.split(",")]
        if any(not x.strip() for x in order):
            raise SettingsError(f"--label-order has an empty label: {args.label_order!r}")
        s["label_order"], origin["label_order"] = order, "--label-order"
    for key, flag in (("min_recall", "--min-recall"), ("min_precision", "--min-precision")):
        entries = [(lab, v, f"{where} [agreement] {key}") for lab, v in s[key].items()]
        entries += [(*_parse_label_value(spec, flag), flag) for spec in (getattr(args, key, None) or [])]
        s[key] = entries
    tail = s["reps"] * (1 - s["confidence"]) / 2
    if tail + 1e-9 < 10:
        raise SettingsError(f"reps {s['reps']} at confidence {s['confidence']:g} leaves {tail:.1f} resample(s) in "
                            "each tail, so the CI end would just be the most extreme draw; use at least "
                            f"{math.ceil(20 / (1 - s['confidence']) - 1e-9)} reps")
    return s, origin, where


def _settings_report(s, thresholds) -> dict:
    out = {k: s[k] for k in LABELS_KEYS}
    out.update({k: s[k] for k in AGREEMENT_KEYS})
    out.update(thresholds)          # min_recall / min_precision, merged by label
    return out


# ---------------------------------------------------------------------------

def _order_and_positions(ds, s, pairs):
    """Label order for the report, and positions on the scale for weights."""
    data_labels = sorted({lab for p in pairs for lab in p[1:3]})
    if s["weights"] != "none":
        twins = numeric_twins(data_labels)
        if twins:
            raise InputError(f"labels {' and '.join(repr(t) for t in twins[0])} are the same number but would sit at "
                             "different places on the scale; add an alias so they are one label")
    if s["label_order"] is not None:
        order = [ds.resolve(x, "label_order") for x in s["label_order"]]
        dupes = sorted({x for x in order if order.count(x) > 1})
        if dupes:
            raise InputError(f"label_order lists {dupes[0]!r} twice (after case and alias matching)")
        if len(order) < 2:
            raise InputError("label_order needs at least two labels")
        unknown = [lab for lab in data_labels if lab not in order]
        if unknown:
            judge = Counter(p[2] for p in pairs if p[2] in unknown)
            human = Counter(p[1] for p in pairs if p[1] in unknown)
            where = [f"judge column: {lab!r} on {judge[lab]} item(s)" for lab in sorted(judge)]
            where += [f"human labels: {lab!r} on {human[lab]} item(s)" for lab in sorted(human)]
            raise InputError(f"labels not in label_order: {'; '.join(where)}")
        return order, (list(range(len(order))) if s["weights"] != "none" else None), order
    order = label_order(pairs)
    if s["weights"] == "none":
        return order, None, None
    if not all(is_numeric(lab) for lab in order):
        bad = [lab for lab in order if not is_numeric(lab)][:3]
        raise InputError(f"--weights {s['weights']} needs ordered labels: set label_order (or --label-order a,b,c); "
                         f"labels such as {', '.join(repr(b) for b in bad)} are not numbers")
    scale = sorted(order, key=float)
    return order, [float(lab) for lab in order], scale


def _resolve_thresholds(ds, entries, labels, key):
    out = {}
    for raw, value, where in entries:
        lab = ds.resolve(raw, where)
        if lab not in labels:
            flag = "--min-recall" if key == "min_recall" else "--min-precision"
            raise InputError(f"{flag}: label {raw!r} not in the data (labels: {', '.join(labels)})")
        out[lab] = (value, where)          # later entries (flags) win over the file
    return {lab: v for lab, (v, _) in out.items()}


def _check(kind, label, basis, confidence, threshold, value, passed, detail):
    return {"kind": kind, "label": label, "basis": basis, "confidence": confidence, "threshold": threshold,
            "value": value, "passed": passed, "detail": detail}


def gate(r, min_kappa=None, min_recall=None, *, s=None, thresholds=None, n_items=None):
    """Threshold checks for one report. Returns (failures, checks).

    With only min_kappa / min_recall (0.2.0 call) it returns the failures
    list alone."""
    legacy = s is None
    if legacy:
        s = {"confidence": 0.95, "gate_basis": "point", "min_kappa": min_kappa, "min_weighted_kappa": None,
             "min_items": None, "weights": "none"}
        thresholds = {"min_recall": {}, "min_precision": {}}
        for spec in min_recall or []:
            label, _, value = spec.rpartition("=")
            if not label:
                raise InputError(f"--min-recall expects LABEL=VALUE, got {spec!r}")
            if label not in r["per_label"]:
                raise InputError(f"--min-recall: label {label!r} not in the data (labels: {', '.join(r['labels'])})")
            thresholds["min_recall"][label] = float(value)
    c = s["confidence"]
    checks = []
    if s["min_kappa"] is not None:
        lo = r["kappa"]["ci"][0]
        ok = r["kappa"]["value"] is not None and lo is not None and not lo < s["min_kappa"]
        shown = "undefined" if lo is None else f"{lo:.3f}"
        checks.append(_check("min_kappa", None, "lower", c, s["min_kappa"], lo, ok,
                             f"kappa CI lower bound {shown} is below --min-kappa {s['min_kappa']}"))
    if s["min_weighted_kappa"] is not None:
        kw = r["kappa_weighted"]
        lo = kw["ci"][0]
        ok = kw["value"] is not None and lo is not None and not lo < s["min_weighted_kappa"]
        shown = "undefined" if lo is None else f"{lo:.3f}"
        checks.append(_check("min_weighted_kappa", None, "lower", c, s["min_weighted_kappa"], lo, ok,
                             f"weighted kappa ({kw['weights']}) CI lower bound {shown} is below "
                             f"--min-weighted-kappa {s['min_weighted_kappa']}"))
    for kind, word in (("min_recall", "recall"), ("min_precision", "precision")):
        for label, threshold in thresholds[kind].items():
            st = r["per_label"][label]
            if s["gate_basis"] == "lower":
                got = None if st[f"{word}_ci"] is None else st[f"{word}_ci"][0]
                what = f"{word} CI lower bound on '{label}' is"
            else:
                got = st[word]
                what = f"{word} on '{label}' is"
            ok = got is not None and not got < threshold
            shown = "n/a" if got is None else f"{got:.1%}"
            checks.append(_check(kind, label, s["gate_basis"], c if s["gate_basis"] == "lower" else None,
                                 threshold, got, ok, f"{what} {shown}, below --{kind.replace('_', '-')} {threshold:.1%}"))
    if s.get("within_humans") is not None:
        x = s["within_humans"]
        hb = r["human_baseline"]
        n_ov = hb["n_items_overlap"] if hb else 0
        lo = hb["alpha_difference"]["ci"][0] if hb else None
        if n_ov < alpha_mod.OVERLAP_FLOOR:
            ok, detail = False, f"too few double-labeled items: {n_ov}; need {alpha_mod.OVERLAP_FLOOR}"
        elif lo is None:
            ok, detail = False, ("the CI of judge-human minus human-human alpha is undefined (too many resamples "
                                 "had a single label)")
        else:
            ok = not lo < -x
            detail = (f"judge-human minus human-human alpha: CI lower bound {lo:.3f} is below -{x:g} "
                      f"(--within-humans {x:g})")
        checks.append(_check("within_humans", None, "lower", c, x, lo, ok, detail))
    if s["min_items"] is not None:
        ok = n_items >= s["min_items"]
        checks.append(_check("min_items", None, "point", None, s["min_items"], n_items, ok,
                             f"only {n_items} items analysed, below --min-items {s['min_items']}"))
    failures = [ch["detail"] for ch in checks if not ch["passed"]]
    return failures if legacy else (failures, checks)


def _dump(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def run(args) -> int:
    from . import baseline as baseline_mod

    try:
        s, origin, where = resolve_settings(args)
        matcher = LabelMatcher(s["case_sensitive"], s["aliases"], s["missing_values"])
        ds = read_dataset(args.csv, id_col=s["id_col"], human_cols=s["human_cols"], judge_col=s["judge_col"],
                          rater_col=s["rater_col"], group=args.group, matcher=matcher)
        pairs = [p[:3] for p in ds.pairs]
        labels, positions, scale = _order_and_positions(ds, s, ds.pairs)
        if s["min_weighted_kappa"] is not None and s["weights"] == "none":
            raise SettingsError("--min-weighted-kappa needs weights: set --weights linear or quadratic "
                                "(or weights in [agreement])")
        thresholds = {key: _resolve_thresholds(ds, s[key], labels, key) for key in ("min_recall", "min_precision")}
        baseline_ok = ds.format == "wide" or (ds.format == "long" and ds.rater_col is not None)
        if s["within_humans"] is not None:
            if ds.format == "long" and ds.rater_col is None:
                raise InputError("--within-humans: ids repeat but there is no rater column; pass --rater-col so "
                                 "duplicate rows can be caught")
            if ds.judge_conflicts:
                raise InputError(f"--within-humans needs one judge label per item; {len(ds.judge_conflicts)} id(s) "
                                 f"have several (e.g. {ds.judge_conflicts[0]!r})")
            if ds.n_items_multi == 0:
                raise InputError("--within-humans needs items with 2 or more human labels; none have")
        baseline_ok = baseline_ok and not ds.judge_conflicts
        base = None
        if s["baseline"] is not None:
            base = baseline_mod.load(s, origin)
            baseline_mod.check_comparable(base, ds, s, scale)
    except (OSError, InputError, SettingsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    skipped_rows = ds.skipped["no_judge_label"] + ds.skipped["no_human_label"]
    if skipped_rows:
        print(f"skipped {skipped_rows} row(s) with an empty human or judge label")
    if where:
        print(f"settings: {where}")
    kw = {"reps": s["reps"], "seed": s["seed"], "confidence": s["confidence"], "positions": positions,
          "weights": s["weights"], "human_baseline": baseline_ok}
    all_rows = report(pairs, labels, **kw)
    all_rows["warnings"] = ds.warnings + all_rows["warnings"]
    if ds.format == "long" and ds.rater_col is None and ds.n_items_multi:
        all_rows["warnings"].append("no human baseline: ids repeat without a rater column, and a duplicated row would "
                                    "look like two labelers who agree; pass --rater-col")
    note = tail_warning(s["reps"], s["confidence"])
    if note:
        all_rows["warnings"].append(note)
    groups = {}
    if args.group:
        for g in sorted({p[3] for p in ds.pairs}, key=lambda x: (x is None, x or "")):
            groups[g] = report([p[:3] for p in ds.pairs if p[3] == g], labels, **kw)
        for g in groups:
            if g in REPORT_KEYS:
                all_rows["warnings"].append(f"group '{g}' is only under `groups` in the JSON report "
                                            "(its name is a report key)")
    print_report("all rows", all_rows, s["confidence"])
    for g, r in groups.items():
        print_report(f"{args.group} = {g}", r, s["confidence"])

    failures, checks = gate(all_rows, s=s, thresholds=thresholds, n_items=ds.n_items)
    base_out = None
    if base is not None:
        b_failures, b_checks, base_out = baseline_mod.compare(base, all_rows, ds, s, labels, scale)
        failures += b_failures
        checks += b_checks

    if args.json:
        dataset = {
            "format": ds.format, "human_cols": ds.human_cols, "rater_col": ds.rater_col,
            "n_rows_read": ds.n_rows_read, "n_items": ds.n_items, "n_items_multi": ds.n_items_multi,
            "n_human_labels": len(pairs), "skipped": ds.skipped,
            "label_order": scale if scale is not None else labels, "fingerprint": ds.fingerprint,
            "judge_blank": ds.judge_blank,
        }
        out = {"schema_version": SCHEMA_VERSION, "tool": "judgeproof agreement", "judgeproof_version": __version__,
               "passed": not failures, "settings": _settings_report(s, thresholds), "dataset": dataset, "all": all_rows,
               "groups": {str(g): r for g, r in groups.items()}}
        for g, r in groups.items():           # 0.2.0 layout: each group also at the top level
            if g not in REPORT_KEYS:
                out[g] = r
        out["gate"] = {"failures": failures, "checks": checks}
        out["baseline"] = base_out
        _dump(args.json, out)
        print(f"\nwrote {args.json}")
    if checks:
        print("\ngate:")
        if base_out is not None and not base_out["fingerprint_match"]:
            print("  note: the baseline was made from different human labels (--baseline-data any)")
        for msg in failures:
            print(f"  [FAIL] {msg}")
        if failures:
            print(f"  BLOCK: {len(failures)} threshold(s) missed; exit 1")
            return 1
        print("  OK: all thresholds met")
    return 0
