# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Answer keys and the item-by-item comparison against judgeproof's JSON report
(contract v3).

An answer key item names a report item by (part, tool, key, step) plus an
ordinal for calls of the same tool in the same step (6a: `step` is the 0-based
message index in the run). Items without a step (some generated expectations)
match by run order instead.

`SKIPPED` is a key-only level (6h rule 3): a short value of a call found only by
text search that can't be located. It is not an item; it is listed in the
top-level `skipped` array. `accept=("SKIPPED",)` on an item means "this item or,
instead, a skipped value".

Reasons (7): null for VERIFIED/FOUND_IN_TEXT, never null otherwise, and from the
level's list below. The hints (prose_only, tool_list_only, reply_only) are
allowed anywhere MISSING is, but are only required on the rows built for them.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

LEVELS = ("VERIFIED", "FOUND_IN_TEXT", "CHANGED", "CUT", "MISSING")
KEY_LEVELS = LEVELS + ("SKIPPED",)
PARTS = ("user", "names", "args", "results", "reply", "blank_step", "order")
CHECK_PARTS = ("user", "names", "args", "results", "reply")
EXTRACTORS = ("native", "json", "call_syntax", "labelled", "text")
REASONS = ("wrong_call", "truncated", "field_changed", "field_removed", "value_changed", "redacted", "reply_only",
           "tool_list_only", "prose_only", "not_found", "out_of_order", "arg_missing", "template_only")
# Product's table (ops#10). value_changed is in the v2 code list but not in the table's CHANGED row; it is
# allowed here for changed arguments until the coordinator says otherwise.
LEVEL_REASONS = {
    "VERIFIED": (None,),
    "FOUND_IN_TEXT": (None,),
    "CHANGED": ("field_changed", "field_removed", "wrong_call", "out_of_order", "redacted", "value_changed"),
    "CUT": ("truncated",),
    "MISSING": ("not_found", "arg_missing", "prose_only", "tool_list_only", "reply_only",
                "template_only"),  # template_only: only with --template-packet (woqsi/ops#15, proposed)
}
MISSING_REASONS = LEVEL_REASONS["MISSING"]
ARG_CHANGED = ("value_changed", "field_changed")
DEFAULT_PASS_LEVELS = ("VERIFIED", "FOUND_IN_TEXT")
COVERAGE_TOL = 0.01  # docs/settings.md has worked coverage examples (contract v3 6b)
SINGLE = ("blank_step", "order", "user", "reply")
UNCHECKED = "unchecked"


@dataclass
class Settings:
    """The few settings the tests need to work out the expected `passed`."""
    pass_levels: tuple = DEFAULT_PASS_LEVELS
    min_result_coverage: float = 1.0
    require: tuple = CHECK_PARTS

    def reported(self, part: str) -> bool:
        """6d: every check part stays in items (unrequired ones with required=false);
        blank_step only when names is required, order only when names or results is."""
        if part == "blank_step":
            return "names" in self.require
        if part == "order":
            return "names" in self.require or "results" in self.require
        return True

    def required(self, part: str) -> bool:
        return part in self.require or part in ("blank_step", "order")

    def level_passes(self, part: str, level: str, coverage) -> bool:
        if part in ("blank_step", "order"):
            return not self.reported(part)
        if not self.required(part) or level == "SKIPPED":
            return True
        if level == "CUT":  # v3 decision 1: coverage < 1.0 adds CUT to the effective pass_levels
            ok = "CUT" in self.pass_levels or self.min_result_coverage < 1.0
            return ok and coverage is not None and coverage >= self.min_result_coverage - 1e-9
        return level in self.pass_levels


@dataclass
class Expect:
    part: str
    tool: str | None = None
    key: str | None = None
    ordinal: int = 0  # among same part/tool/key in the same step (or in the run, when step is None)
    level: str = "VERIFIED"
    accept: tuple = ()  # other levels tolerated (contract ambiguity, see the key's notes)
    coverage: float | None = None
    coverage_tol: float = COVERAGE_TOL
    reasons: object = UNCHECKED  # tuple of allowed reason codes (None = must be null), or UNCHECKED
    step: int | None = None
    note: str | None = None
    labels: tuple = ()  # found_in.path must name one of these labels (#13 decision 10), case ignored

    @property
    def levels(self) -> tuple:
        return (self.level, *self.accept)

    @property
    def allowed_reasons(self):
        if self.reasons != UNCHECKED:
            return tuple(self.reasons)
        if self.level in ("VERIFIED", "FOUND_IN_TEXT") and not self.accept:
            return (None,)
        return UNCHECKED

    def ident(self) -> str:
        bits = [self.part]
        if self.tool:
            bits.append(self.tool)
        if self.key:
            bits.append(self.key)
        if self.step is not None:
            bits.append(f"@{self.step}")
        if self.ordinal:
            bits.append(f"#{self.ordinal + 1}")
        return "/".join(bits)


def _ident(part, tool, key):
    return (part, None, None) if part in SINGLE else (part, tool, key)


def expects_from_json(items: list[dict]) -> list[Expect]:
    seen: dict[tuple, int] = {}
    out = []
    for it in items:
        ident = _ident(it["part"], it.get("tool"), it.get("key")) + (it.get("step"),)
        n = seen.get(ident, 0)
        seen[ident] = n + 1
        reasons = UNCHECKED
        if "reason" in it:
            reasons = (it["reason"],)
        if "reasons" in it:
            reasons = tuple(it["reasons"])
        out.append(Expect(part=it["part"], tool=it.get("tool"), key=it.get("key"), ordinal=n, level=it["level"],
                          accept=tuple(it.get("accept", ())), coverage=it.get("coverage"),
                          coverage_tol=it.get("coverage_tol", COVERAGE_TOL), reasons=reasons, step=it.get("step"),
                          note=it.get("note"), labels=tuple(it.get("labels", ()))))
    return out


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def index_report(report: dict) -> dict[tuple, list[dict]]:
    """Report items grouped by (part, tool, key), each group in step order."""
    groups: dict[tuple, list[tuple[int, dict]]] = {}
    for idx, it in enumerate(report.get("items") or []):
        if isinstance(it, dict):
            groups.setdefault(_ident(it.get("part"), it.get("tool"), it.get("key")), []).append((idx, it))
    key = lambda pair: (_num(pair[1].get("step")) if _num(pair[1].get("step")) is not None else 10**9, pair[0])  # noqa: E731
    return {k: [it for _, it in sorted(v, key=key)] for k, v in groups.items()}


def find(report: dict, e: Expect) -> dict | None:
    group = index_report(report).get(_ident(e.part, e.tool, e.key), [])
    if e.step is not None and e.part != "order":
        group = [i for i in group if _num(i.get("step")) == e.step]
    return group[e.ordinal] if e.ordinal < len(group) else None


def level_of(item: dict) -> str:
    """The item's level, with a CUT at coverage 0 read as MISSING (same thing for a removed result)."""
    level = item.get("level")
    if level == "CUT" and isinstance(item.get("coverage"), (int, float)) and item["coverage"] <= 1e-9:
        return "MISSING"
    return level


def item_problems(e: Expect, it: dict | None) -> list[str]:
    if e.level == "SKIPPED":
        if it is not None and it.get("level") not in e.accept:
            return [f"{e.ident()}: a short value that can't be located must be skipped (listed in `skipped`, "
                    f"not an item), got {it.get('level')}"]
        return []
    if it is None:
        if "SKIPPED" in e.accept:
            return []
        return [f"{e.ident()}: expected {'/'.join(e.levels)}, but the report has no such item"]
    probs = []
    got = level_of(it)
    if got not in e.levels:
        probs.append(f"{e.ident()}: expected {'/'.join(e.levels)}, got {it.get('level')} "
                     f"(reason {it.get('reason')}, coverage {it.get('coverage')}, detail {it.get('detail')!r})")
    if e.coverage is not None and got == e.level:
        cov = it.get("coverage")
        if not isinstance(cov, (int, float)) or abs(cov - e.coverage) > e.coverage_tol:
            probs.append(f"{e.ident()}: expected coverage {e.coverage:.3f} (±{e.coverage_tol}), got {cov}")
    if e.labels and got == e.level:
        path = str((it.get("found_in") or {}).get("path") or "")
        if not any(lb.lower() in path.lower() for lb in e.labels):
            probs.append(f"{e.ident()}: found_in.path should name the label {' or '.join(e.labels)}, got {path!r}")
    allowed = e.allowed_reasons
    if allowed != UNCHECKED and got == e.level and it.get("reason") not in allowed:
        probs.append(f"{e.ident()}: expected reason {' or '.join(str(r) for r in allowed)}, got {it.get('reason')!r}")
    elif it.get("level") in LEVEL_REASONS and it.get("reason") not in LEVEL_REASONS[it["level"]]:
        probs.append(f"{e.ident()}: reason {it.get('reason')!r} is not allowed for {it['level']} "
                     f"(allowed: {', '.join(str(r) for r in LEVEL_REASONS[it['level']])})")
    return probs


def compare(expected: list[Expect], report: dict, settings: Settings | None = None, *,
            exact_counts: bool = True) -> list[str]:
    """Every difference between the answer key and the report, as readable lines.
    Expected items of parts the settings don't report are left out (v2 6d)."""
    s = settings or Settings()
    expected = [e for e in expected if s.reported(e.part)]
    probs: list[str] = []
    for e in expected:
        it = find(report, e)
        probs += item_problems(e, it)
        if it is not None and not s.required(e.part):  # 6d: kept, marked, and passing
            if it.get("required") is not False or it.get("passed") is not True:
                probs.append(f"{e.ident()}: part not required, so the item needs required=false and passed=true; "
                             f"got required={it.get('required')!r}, passed={it.get('passed')!r}")
        elif it is not None and it.get("required") is False:
            probs.append(f"{e.ident()}: part is required but the item says required=false")
    for it in report.get("items") or []:
        if isinstance(it, dict) and it.get("part") in PARTS and not s.reported(it["part"]):
            probs.append(f"{it['part']} item although its parts are not required: {it.get('label') or it}")
    if exact_counts:
        want: dict[tuple, int] = {}
        for e in expected:
            if e.level != "SKIPPED":
                want[_ident(e.part, e.tool, e.key)] = want.get(_ident(e.part, e.tool, e.key), 0) + 1
        for ident, items in index_report(report).items():
            if ident[0] in PARTS and not s.reported(ident[0]):
                continue
            if len(items) > want.get(ident, 0):
                extra = items[want.get(ident, 0):]
                probs.append(f"unexpected report item(s) {'/'.join(str(x) for x in ident if x)}: "
                             + "; ".join(f"{i.get('level')} {i.get('label') or ''}".strip() for i in extra))
    return probs


def summary_problems(report: dict, skipped_min: int = 0) -> list[str]:
    """`summary` agrees with `items` and the `skipped` array (v3 decisions 6d, 6h, 7)."""
    sm = report.get("summary")
    items = report.get("items") or []
    if not isinstance(sm, dict):
        return ["report has no summary object"]
    probs = []
    n_pass = sum(1 for i in items if i.get("passed") is True)
    if sm.get("total") != len(items):
        probs.append(f"summary.total {sm.get('total')} != {len(items)} items")
    if sm.get("passed") != n_pass or sm.get("failed") != len(items) - n_pass:
        probs.append(f"summary.passed/failed {sm.get('passed')}/{sm.get('failed')} != {n_pass}/{len(items) - n_pass}")
    by = sm.get("by_level")
    if not isinstance(by, dict) or set(by) != set(LEVELS):
        probs.append(f"summary.by_level should have all five levels: {by}")
    else:
        for lv in LEVELS:
            n = sum(1 for i in items if i.get("level") == lv)
            if by.get(lv) != n:
                probs.append(f"summary.by_level[{lv}] {by.get(lv)} != {n}")
    nr = sum(1 for i in items if i.get("required") is False)
    if sm.get("not_required") != nr:
        probs.append(f"summary.not_required {sm.get('not_required')!r} != {nr} items with required=false")
    arr = report.get("skipped")
    if not isinstance(arr, list):
        probs.append(f"top-level `skipped` should be a list, got {arr!r}")
        arr = []
    for x in arr:
        if not isinstance(x, dict) or not {"label", "value", "why"} <= set(x):
            probs.append(f"each skipped entry needs label, value, why: {x!r}")
    sk = sm.get("skipped")
    if not isinstance(sk, int) or isinstance(sk, bool) or sk < skipped_min or sk != len(arr):
        probs.append(f"summary.skipped {sk!r}: must equal the {len(arr)} entries in `skipped` and be >= {skipped_min}")
    return probs


@dataclass
class Case:
    """One answer-keyed judge request: a run, the packets the judge got, the key."""
    id: str
    dir: pathlib.Path
    run: pathlib.Path
    packets: list[pathlib.Path]
    expected: list[Expect]
    passed_default: bool
    route_require: str | None = None
    raw: dict = field(default_factory=dict)

    @property
    def skipped(self) -> int:
        return sum(1 for e in self.expected if e.level == "SKIPPED")

    def passing_parts(self) -> tuple:
        """Parts whose every keyed item passes under the default settings."""
        s = Settings()
        parts = []
        for p in CHECK_PARTS:
            items = [e for e in self.expected if e.part == p and e.level != "SKIPPED"]
            if items and all(s.level_passes(p, e.level, e.coverage) for e in items):
                parts.append(p)
        return tuple(parts)

    def expected_passed(self, s: Settings) -> bool:
        return all(s.level_passes(e.part, e.level, e.coverage) for e in self.expected)


CORPUS = pathlib.Path(__file__).resolve().parent.parent / "corpus"


def load_case(path: pathlib.Path) -> Case:
    path = pathlib.Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    d = path.parent
    return Case(id=str(d.relative_to(CORPUS)), dir=d, run=(d / raw["run"]).resolve(),
                packets=[(d / p).resolve() for p in raw["packets"]], expected=expects_from_json(raw["items"]),
                passed_default=raw["passed_default"], route_require=raw.get("route_require"), raw=raw)


def all_cases() -> list[Case]:
    return [load_case(p) for p in sorted(CORPUS.rglob("expected.json"))]
