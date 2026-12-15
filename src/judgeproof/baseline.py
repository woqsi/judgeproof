# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The regression gate: compare this run with a saved `agreement --json` report.

It compares point estimates on the same human labels: the drop in kappa
(and weighted kappa) and in each label's recall, against margins you set.
The human labels must be the same (the report's fingerprint), and so must
the settings that decide what a label is; `baseline_data = any` lifts that.
A judge that now leaves pairs blank fails (`baseline_items`), whatever
`baseline_data` says, because dropping hard items would otherwise raise its
score.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter

from . import __version__
from .labels import InputError
from .settings import SettingsError

SUPPORTED = ("1",)
LABEL_SETTINGS = ("aliases", "case_sensitive", "missing_values", "label_order", "weights")
MIN_LABELS = 10     # same threshold as the "very uncertain" recall warning
EPS = 1e-9          # 0.80 -> 0.70 against a 0.10 margin must pass
NOISY_BELOW = 200   # QA's noise simulation, woqsi/ops#8


def load(s, origin) -> dict:
    if s["max_kappa_drop"] is None and s["max_recall_drop"] is None:
        raise SettingsError("--baseline needs a margin: set --max-kappa-drop and/or --max-recall-drop "
                            "(or max_kappa_drop / max_recall_drop in [agreement]); for example "
                            "--max-kappa-drop 0.05 --max-recall-drop 0.10. How to size them: "
                            "https://github.com/woqsi/judgeproof/blob/main/docs/settings.md#the-regression-gate")
    path = s["baseline"]
    if not os.path.isfile(path):
        raise SettingsError(f"baseline file not found: {path}")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise InputError(f"cannot read baseline {path}: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("all"), dict) or "kappa" not in data["all"]:
        raise InputError(f"baseline {path} is not an `agreement --json` report")
    version = data.get("schema_version")
    if version is None:
        if data.get("tool") is not None:
            raise InputError(f"baseline {path} is not an `agreement --json` report")
        if s["baseline_data"] != "any":
            raise InputError(f"baseline {path} comes from judgeproof 0.2.0 or earlier and has no fingerprint of its "
                             "human labels; regenerate it with this version, or pass --baseline-data any")
        version = "0"
    elif data.get("tool") != "judgeproof agreement":
        raise InputError(f"baseline {path} is not an `agreement --json` report")
    elif version not in SUPPORTED:
        raise InputError(f"baseline {path} has schema_version {version!r}, which this version "
                         f"(judgeproof {__version__}) doesn't read; regenerate it with this version")
    data["_path"], data["_version"] = path, version
    return data


def _norm(key, value):
    if key == "aliases":
        return {k: sorted(v) for k, v in (value or {}).items()}
    if key == "missing_values":
        return sorted(value or [])
    return value


def check_comparable(base, ds, s, scale) -> None:
    """Exit-2 problems: data or settings that make the numbers incomparable."""
    path = base["_path"]
    b_settings = base.get("settings") or {}
    b_weights = b_settings.get("weights", "none")
    if b_weights != s["weights"]:
        raise InputError(f"baseline {path} used weights = {b_weights!r}, this run uses {s['weights']!r}; "
                         "compare runs with the same weights")
    b_fp = (base.get("dataset") or {}).get("fingerprint")
    if s["baseline_data"] == "same":
        if b_fp != ds.fingerprint:
            raise InputError(f"baseline {path} was made from different human labels (fingerprint differs), so its "
                             "numbers aren't comparable; regenerate it on this data, or pass --baseline-data any")
        for key in LABEL_SETTINGS:
            if _norm(key, b_settings.get(key)) != _norm(key, s[key]):
                raise InputError(f"baseline {path} used {key} = {json.dumps(b_settings.get(key))}, this run uses "
                                 f"{json.dumps(s[key])}; label settings must match, or pass --baseline-data any")
    if s["weights"] != "none" and s["label_order"] is not None:
        b_order = (base.get("dataset") or {}).get("label_order")
        if b_order != scale:
            raise InputError(f"baseline {path} put the labels in the order {b_order}, this run uses {scale}; "
                             "weighted kappa compares only on the same scale")


def _value(block):
    v = (block or {}).get("value")
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def _check(kind, measure, label, threshold, value, passed, detail):
    return {"kind": kind, "measure": measure, "label": label, "basis": "point", "confidence": None,
            "threshold": threshold, "value": value, "passed": passed, "detail": detail}


def compare(base, cur, ds, s, labels, scale):
    """(failures, checks, report block) for the regression gate."""
    b_all = base["all"]
    fp_match = (base.get("dataset") or {}).get("fingerprint") == ds.fingerprint
    checks, warnings = [], []
    out = {"path": base["_path"], "schema_version": base["_version"],
           "judgeproof_version": base.get("judgeproof_version"), "fingerprint_match": fp_match,
           "n_items": (base.get("dataset") or {}).get("n_items"),
           "kappa_drop": None, "kappa_weighted_drop": None, "recall_drop": {}, "warnings": warnings}

    # baseline_items: the judge must not drop pairs the baseline analysed,
    # whatever baseline_data says. (a) the number of pairs; (b) which pairs:
    # every (id, labeler) the judge left blank now must have been blank then.
    b_data = base.get("dataset") or {}
    b_pairs = b_data.get("n_human_labels", b_all.get("n_rows"))
    n_pairs = len(ds.pairs)
    if isinstance(b_pairs, int):
        checks.append(_check("baseline_items", "n_human_labels", None, b_pairs, n_pairs, n_pairs >= b_pairs,
                             f"{b_pairs - n_pairs} fewer judge-vs-human pairs than the baseline ({b_pairs} -> {n_pairs})"))
    if "judge_blank" not in b_data:
        warnings.append("the baseline report doesn't list which pairs its judge left blank (it comes from an older "
                        "build), so only the number of pairs is compared; regenerate it to compare which pairs")
    else:
        before = Counter(tuple(x) for x in b_data["judge_blank"] or [])
        new_blanks = sorted((Counter(tuple(x) for x in ds.judge_blank) - before).elements())
        example = f" (e.g. id {new_blanks[0][0]!r}, labeler {new_blanks[0][1]!r})" if new_blanks else ""
        checks.append(_check("baseline_items", "judge_blank", None, 0, len(new_blanks), not new_blanks,
                             f"{len(new_blanks)} judge-vs-human pair(s) the baseline analysed have no judge label "
                             f"now{example}"))

    def kappa_check(measure, b_block, c_block, name):
        b, c = _value(b_block), _value(c_block)
        if b is None:
            warnings.append(f"the baseline's {name} is undefined, so it isn't compared")
            return None
        margin = s["max_kappa_drop"]
        if c is None:
            checks.append(_check("baseline_kappa", measure, None, margin, None, False,
                                 f"{name} is undefined now (baseline {b:.3f})"))
            return None
        drop = b - c
        checks.append(_check("baseline_kappa", measure, None, margin, drop, not drop - margin > EPS,
                             f"{name} dropped by {drop:.3f} ({b:.3f} -> {c:.3f}), more than --max-kappa-drop {margin:g}"))
        return drop

    if s["max_kappa_drop"] is not None and ds.n_items < NOISY_BELOW:
        warnings.append(f"only {ds.n_items} items: run-to-run noise alone can trip a small kappa margin. A judge that "
                        "changes 5% of its labels between runs trips a 0.05 margin in about 1 run in 7 at 100 items "
                        "and 1 in 12 at 200; run the judge at temperature 0, use a bigger margin, or label more")
    if s["max_kappa_drop"] is not None:
        out["kappa_drop"] = kappa_check("kappa", b_all.get("kappa"), cur["kappa"], "kappa")
        if s["weights"] != "none":
            out["kappa_weighted_drop"] = kappa_check("kappa_weighted", b_all.get("kappa_weighted"),
                                                     cur["kappa_weighted"], f"weighted kappa ({s['weights']})")
    if s["max_recall_drop"] is not None:
        margin = s["max_recall_drop"]
        for label, b_st in (b_all.get("per_label") or {}).items():
            if (b_st.get("human_count") or 0) < MIN_LABELS or b_st.get("recall") is None:
                continue
            c_st = cur["per_label"].get(label)
            if c_st is None or c_st["recall"] is None:
                checks.append(_check("baseline_recall", "recall", label, margin, None, False,
                                     f"label '{label}' ({b_st['human_count']} human labels in the baseline) "
                                     "is missing from this run"))
                continue
            if c_st["human_count"] < MIN_LABELS:
                continue
            drop = b_st["recall"] - c_st["recall"]
            out["recall_drop"][label] = drop
            checks.append(_check("baseline_recall", "recall", label, margin, drop, not drop - margin > EPS,
                                 f"recall on '{label}' dropped by {drop:.1%} ({b_st['recall']:.1%} -> "
                                 f"{c_st['recall']:.1%}), more than --max-recall-drop {margin:.1%}"))
    print_baseline(out, b_all, cur, s)
    return [c["detail"] for c in checks if not c["passed"]], checks, out


def _ci(block):
    ci = (block or {}).get("ci95")
    if not ci or ci[0] is None or (isinstance(ci[0], float) and math.isnan(ci[0])):
        return "undefined"
    return f"{ci[0]:.3f} to {ci[1]:.3f}"


def print_baseline(out, b_all, cur, s):
    same = "yes" if out["fingerprint_match"] else "NO (--baseline-data any)"
    print(f"\n== baseline: {out['path']} (judgeproof {out['judgeproof_version'] or 'unknown'}) ==")
    print(f"same human labels: {same}")
    if out["kappa_drop"] is not None:
        print(f"kappa: {_value(b_all['kappa']):.3f} -> {cur['kappa']['value']:.3f}, drop {out['kappa_drop']:.3f}  "
              f"(95% CI then {_ci(b_all['kappa'])}, now {_ci(cur['kappa'])})")
    if out["kappa_weighted_drop"] is not None:
        print(f"weighted kappa: drop {out['kappa_weighted_drop']:.3f}  (95% CI then "
              f"{_ci(b_all.get('kappa_weighted'))}, now {_ci(cur['kappa_weighted'])})")
    for label, drop in out["recall_drop"].items():
        print(f"recall on '{label}': drop {drop:.1%}")
    for msg in out["warnings"]:
        print(f"warning: {msg}")
