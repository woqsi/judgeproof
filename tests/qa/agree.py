# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Helpers for the 0.3.0 `agreement` contract tests (woqsi/ops#8, decided 6 Dec 2026).

Built from the contract only: the tests read the exit code, the JSON report
(`--json`) and, where the contract names a warning, the printed text. They
never import judgeproof internals other than `cli.main`.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import pathlib
from dataclasses import dataclass

from .cli import Outcome, judgeproof

# Settings keys the contract defines (PRODUCT.md 2.3, as amended by section 6 of the reply).
LABELS_KEYS = ("id_col", "human_cols", "judge_col", "rater_col", "case_sensitive", "aliases", "label_order",
               "missing_values")
AGREEMENT_KEYS = ("confidence", "reps", "seed", "weights", "min_kappa", "min_weighted_kappa", "min_recall",
                  "min_precision", "min_items", "within_humans", "gate_basis", "baseline", "max_kappa_drop",
                  "max_recall_drop", "baseline_data")
CHECK_KINDS = {"min_kappa", "min_weighted_kappa", "min_recall", "min_precision", "min_items", "within_humans",
               "baseline_kappa", "baseline_recall", "baseline_items"}
RESERVED_TOP = ("all", "gate", "groups", "schema_version", "tool", "judgeproof_version", "passed", "settings",
                "dataset", "baseline")

# A run gets this many resamples unless a test says otherwise: 400 is the smallest value the
# reps rule accepts at 95% (400 x 0.025 = 10 draws per tail), so tests stay fast.
FAST_REPS = 400


def write_csv(path: pathlib.Path, header, rows, *, bom=False, newline="\n") -> pathlib.Path:
    """Write a CSV with the csv module (quotes where needed)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=newline)
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in r])
    path = pathlib.Path(path)
    path.write_text(buf.getvalue(), encoding="utf-8-sig" if bom else "utf-8", newline="")
    return path


def single(path, pairs, *, ids=None, extra=None, **kw):
    """`id,human,judge` from (human, judge) pairs. `extra` = {column: values}."""
    extra = extra or {}
    ids = ids or [f"t{i:05d}" for i in range(len(pairs))]
    header = ["id", "human", "judge", *extra]
    rows = [[i, h, j, *(extra[c][n] for c in extra)] for n, (i, (h, j)) in enumerate(zip(ids, pairs))]
    return write_csv(path, header, rows, **kw)


def wide(path, items, n_humans=None, *, extra=None):
    """`id,ann_1..ann_m,judge` from (humans tuple, judge); None = blank cell."""
    n_humans = n_humans or max(len(h) for h, _ in items)
    extra = extra or {}
    header = ["id", *[f"ann_{k + 1}" for k in range(n_humans)], "judge", *extra]
    rows = []
    for n, (hs, j) in enumerate(items):
        hs = list(hs) + [None] * (n_humans - len(hs))
        rows.append([f"t{n:05d}", *hs, j, *(extra[c][n] for c in extra)])
    return write_csv(path, header, rows)


def wide_flags(n_humans):
    out = []
    for k in range(n_humans):
        out += ["--human-col", f"ann_{k + 1}"]
    return out


def long_rows(items, *, rater=True):
    """Long-format rows from the same (humans, judge) items as `wide`: one row per non-blank label."""
    rows = []
    for n, (hs, j) in enumerate(items):
        for k, h in enumerate(hs):
            if h is None:
                continue
            rows.append([f"t{n:05d}", f"r{k + 1}", h, j] if rater else [f"t{n:05d}", h, j])
    return rows


def long(path, items, *, rater=True):
    header = ["id", "rater", "human", "judge"] if rater else ["id", "human", "judge"]
    return write_csv(path, header, long_rows(items, rater=rater))


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(str(k), ensure_ascii=False)} = {toml_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(v)


def toml(tables: dict, prefix: str = "") -> str:
    """{table: {key: value}} as TOML text; prefix 'tool.judgeproof.' for pyproject.toml."""
    out = []
    for name, body in tables.items():
        out.append(f"[{prefix}{name}]")
        for k, v in body.items():
            out.append(f"{json.dumps(k) if not k.isidentifier() else k} = {toml_value(v)}")
        out.append("")
    return "\n".join(out)


def write_config(tmp_path, tables: dict, name="judgeproof.toml") -> pathlib.Path:
    p = pathlib.Path(tmp_path) / name
    p.write_text(toml(tables, "tool.judgeproof." if name == "pyproject.toml" else ""), encoding="utf-8")
    return p


def _strict_load(text: str):
    def bad(token):
        raise ValueError(f"non-JSON constant {token} in the report")
    return json.loads(text, parse_constant=bad)


@dataclass
class Run:
    out: Outcome
    report: dict | None
    json_text: str | None

    @property
    def code(self):
        return self.out.code

    @property
    def text(self):
        return self.out.stdout + self.out.stderr

    def explain(self):
        return self.out.explain()

    @property
    def json_path(self):
        """The --json file this run wrote (the last argument)."""
        return pathlib.Path(self.out.argv[-1])

    def checks(self, kind=None, label=None):
        cs = ((self.report or {}).get("gate") or {}).get("checks") or []
        return [c for c in cs if (kind is None or c.get("kind") == kind) and (label is None or c.get("label") == label)]

    def failed(self, kind):
        return [c for c in self.checks(kind) if c.get("passed") is False]


_n = 0


def agree(csv_path, *flags, workdir, cwd=None, reps=FAST_REPS, json_out=True) -> Run:
    """`judgeproof agreement CSV [--reps R] FLAGS --json OUT` in-process; report loaded strictly (no NaN)."""
    global _n
    _n += 1
    workdir = pathlib.Path(workdir)
    args = ["agreement", str(csv_path)]
    if reps is not None and "--reps" not in [str(f) for f in flags]:
        args += ["--reps", str(reps)]
    args += [str(f) for f in flags]
    out_path = None
    if json_out:
        out_path = workdir / f"agreement-{_n}.json"
        args += ["--json", str(out_path)]
    out = judgeproof(*args, cwd=cwd or workdir)
    report = text = None
    if out_path is not None and out_path.is_file():
        text = out_path.read_text(encoding="utf-8")
        try:
            report = _strict_load(text)
        except ValueError as exc:
            out.report_error = str(exc)
    out.report = report
    return Run(out=out, report=report, json_text=text)


def num(x):
    """A report number (`null` allowed) as float or None."""
    return None if x is None else float(x)


def fingerprint(items: dict) -> str:
    """The contract's dataset.fingerprint: {id: [human labels after normalisation]}, items with 1+ label."""
    lines = [json.dumps([i, sorted(labs)], ensure_ascii=False, separators=(",", ":"))
             for i, labs in sorted(items.items()) if labs]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def no_nan_anywhere(obj, path="$"):
    """Paths in a loaded report that hold NaN or infinity (should be none: `null` instead)."""
    bad = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad += no_nan_anywhere(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for n, v in enumerate(obj):
            bad += no_nan_anywhere(v, f"{path}[{n}]")
    return bad


def schema_path() -> pathlib.Path | None:
    """agreement.schema.json in the package folder, else docs/ at the repo root."""
    import judgeproof

    pkg = pathlib.Path(judgeproof.__file__).parent / "agreement.schema.json"
    if pkg.is_file():
        return pkg
    docs = pathlib.Path(__file__).resolve().parents[2] / "docs" / "agreement.schema.json"
    return docs if docs.is_file() else None


def pf_pairs(n, *, minority=0.3, acc=0.9, seed=0, labels=("pass", "fail")):
    """n (human, judge) pairs: two labels, `minority` share of labels[1], judge right with prob `acc`."""
    import random

    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        h = labels[1] if rnd.random() < minority else labels[0]
        j = h if rnd.random() < acc else (labels[0] if h == labels[1] else labels[1])
        out.append((h, j))
    return out


def ordinal_pairs(n, *, acc=0.6, seed=0, k=5):
    """n (human, judge) pairs on a 1..k scale, judge off by one or two when wrong."""
    import random

    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        h = rnd.randint(1, k)
        j = h if rnd.random() < acc else min(k, max(1, h + rnd.choice([-2, -1, -1, 1, 1, 2])))
        out.append((str(h), str(j)))
    return out


def panel_items(n, *, humans=2, acc_h=0.85, acc_j=0.85, minority=0.3, seed=0, labels=("pass", "fail")):
    """n wide items: `humans` labels each (all present) and a judge label, around a hidden truth."""
    import random

    rnd = random.Random(seed)
    items = []
    flip = {labels[0]: labels[1], labels[1]: labels[0]}
    for _ in range(n):
        t = labels[1] if rnd.random() < minority else labels[0]
        hs = tuple(t if rnd.random() < acc_h else flip[t] for _ in range(humans))
        j = t if rnd.random() < acc_j else flip[t]
        items.append((hs, j))
    return items
