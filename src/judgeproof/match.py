# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Event-to-event matching: what the run had against what the judge was shown.

Every item gets a confidence level:
  VERIFIED       a parser extracted it and it matches exactly
  FOUND_IN_TEXT  only the text-search fallback found it
  CHANGED        present but different (the detail says what)
  CUT            a result present only in part (`coverage` gives the share)
  MISSING        not there

Packets are matched one at a time; for each item the best finding across
packets counts ("content found in any of them counts").
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import closest
from . import textsearch as ts
from .events import (
    EXTRACTOR_RANK,
    Call,
    Compare,
    Result,
    Run,
    bare_cut_allowed,
    leaf_weight,
    leaves,
    norm_text,
    real_diffs,
    show,
    without_cut_marker,
    written_length,
)
from .extract import Packet
from .settings import Settings

_RANK = {"VERIFIED": 4, "FOUND_IN_TEXT": 3, "CUT": 2, "CHANGED": 1, "SKIPPED": 0.5, "MISSING": 0}
# SKIPPED is internal: a short value no parser found. It never becomes an item;
# it goes to the report's `skipped` list.
_MIN_CUT_PREFIX = 16


@dataclass
class Finding:
    level: str
    coverage: float | None = None
    detail: str = ""
    packet: str | None = None
    extractor: str | None = None
    path: str | None = None
    pos: tuple | None = None   # set only for parser finds; used by the order check
    reason: str | None = None
    # Every equally good find, as (kind, identity, where): kind is "parsed", "name" (a call shown
    # by name only), "text" or "occurrence" (user message / reply); used by the canary check.
    copies: tuple = ()

    def found_in(self):
        if self.level == "MISSING" or self.packet is None:
            return None
        return {"packet": self.packet, "extractor": self.extractor, "path": self.path}


@dataclass
class Item:
    part: str
    step: int | None
    tool: str | None
    key: str | None
    label: str
    level: str
    coverage: float | None
    detail: str
    found_in: dict | None
    passed: bool
    reason: str | None = None
    required: bool = True
    copies: tuple = ()                  # not in the report; for the canary check
    template_found_in: dict | None = None

    def as_dict(self) -> dict:
        return {"part": self.part, "step": self.step, "tool": self.tool, "key": self.key, "label": self.label,
                "required": self.required, "level": self.level, "reason": self.reason, "coverage": self.coverage,
                "detail": self.detail, "found_in": self.found_in, "passed": self.passed}


def compare_for(settings: Settings) -> Compare:
    return Compare(number_tolerance=settings.number_tolerance, case_sensitive=settings.case_sensitive,
                   ignore_fields=tuple(settings.ignore_fields), redaction_markers=tuple(settings.redaction_markers))


# ---------- calls ----------

def _names_equal(a: str, b: str, cmp: Compare) -> bool:
    """Tool names always match exactly (case_sensitive applies to values only)."""
    return a.strip() == b.strip()


def judge_args(run_call: Call, judge_call: Call) -> dict | None:
    """The judge call's arguments, keyed like the run call's (positional
    call-syntax arguments are mapped onto the run's keys in order)."""
    if judge_call.args is None:
        return None
    args = {k: v for k, v in judge_call.args.items() if not re.fullmatch(r"_\d+", str(k))}
    if judge_call.positional:
        run_keys = [k for k in (run_call.args or {}) if k not in args]
        for i, key in enumerate(run_keys):
            if f"_{i}" in judge_call.args:
                args[key] = judge_call.args[f"_{i}"]
    return args


def _call_score(rc: Call, jc: Call, cmp: Compare):
    if not _names_equal(rc.name, jc.name, cmp):
        return None
    run_args = rc.args or {}
    if jc.args is None:
        return (0, 0, 0)
    if jc.extractor == "call_syntax" and not jc.args and run_args:
        return None   # "call lookup_order() first" in a rubric is not the call
    args = judge_args(rc, jc)
    keys = [k for k in run_args if not cmp.ignored(str(k))]
    equal = sum(1 for k in keys if k in args and not real_diffs(cmp.diff(run_args[k], args[k], str(k))))
    return (int(equal == len(keys)), equal, 1)


_RARE = 50
_FULL_COMPARE = 64   # pools up to this size are compared in full, without the index


def copy_group(path: str | None, extractor: str | None) -> str:
    """Which copy of the trajectory a find belongs to. A prompt may show the
    run twice (DeepEval's trace has `tools_called` and `children`); matching
    prefers one copy for every event, so order is judged within one copy."""
    if not path:
        return ""
    if extractor == "json":
        return re.sub(r"\[\d+\](?:\.[^.\[]+)*$", "", path)
    if extractor == "native":
        return "native"
    return path.split(" @")[0]


def _fingerprints(value) -> set:
    """Normalised scalar values of a JSON value, for the candidate index."""
    out = set()
    for _, _, v in leaves(value):
        if v is None or isinstance(v, bool):
            continue
        text = norm_text(str(v), False)[:200]
        if len(text) >= 3:
            out.add(text)
    return out


class _Index:
    """Which candidates share a value with an event. Lets long runs compare
    each event with the few candidates that could be it, not all of them."""

    def __init__(self, values: dict):
        self.by_value: dict = {}
        for cid, value in values.items():
            for fp in _fingerprints(value):
                self.by_value.setdefault(fp, []).append(cid)

    def narrow(self, value, pool: list) -> list:
        """Only for long runs: a small pool is compared in full, so a call
        whose rare value was changed is still found (and reported CHANGED)."""
        if len(pool) <= _FULL_COMPARE:
            return pool
        fps = _fingerprints(value)
        if not fps:
            return pool
        allowed = set(pool)
        rare = {c for fp in fps for c in self.by_value.get(fp, ()) if len(self.by_value[fp]) <= _RARE}
        rare &= allowed
        if rare:
            return [c for c in pool if c in rare]
        return pool


def _assign_calls(run: Run, packet: Packet, cmp: Compare) -> dict[int, Call]:
    by_name: dict = {}
    for ji, jc in enumerate(packet.calls):
        by_name.setdefault(jc.name.strip(), []).append(ji)
    index = _Index({ji: jc.args for ji, jc in enumerate(packet.calls) if jc.args})
    pairs = []
    for ri, rc in enumerate(run.calls):
        same_name = by_name.get(rc.name.strip(), [])
        pool = index.narrow(rc.args, same_name) if rc.args else same_name
        if pool is not same_name:   # keep calls shown without arguments in the running
            pool = sorted(set(pool) | {ji for ji in same_name if packet.calls[ji].args is None})
        for ji in pool:
            jc = packet.calls[ji]
            score = _call_score(rc, jc, cmp)
            if score is not None:
                pairs.append((score, -EXTRACTOR_RANK.get(jc.extractor, 9), -ri, -ji, ri, ji))
    # the copy of the trajectory that shows most calls best is preferred on ties
    top: dict = {}
    for score, *_, ri, _ji in pairs:
        top[ri] = max(top.get(ri, score), score)
    coverage: dict = {}
    for score, _, _, _, ri, ji in pairs:
        if score == top[ri]:
            coverage.setdefault(copy_group(packet.calls[ji].path, packet.calls[ji].extractor), set()).add(ri)
    main = max(coverage, key=lambda g: len(coverage[g]), default="")
    pairs = [(score, copy_group(packet.calls[ji].path, packet.calls[ji].extractor) == main, *rest)
             for score, *rest in pairs for ji in [rest[-1]]]
    pairs.sort(reverse=True)
    out: dict[int, Call] = {}
    used: set = set()
    for *_, ri, ji in pairs:
        if ri in out or ji in used:
            continue
        out[ri] = packet.calls[ji]
        used.add(ji)
    # identical run calls (a retry) take the judge's copies in the order shown
    same: dict = {}
    for ri in out:
        rc = run.calls[ri]
        same.setdefault((rc.name, json.dumps(rc.args, sort_keys=True, default=str)), []).append(ri)
    for group in same.values():
        if len(group) > 1:
            shown = sorted((out[ri] for ri in group), key=lambda c: c.pos)
            for ri, jc in zip(sorted(group), shown):
                out[ri] = jc
    # the copies of a call, whatever was assigned: every judge call that shows it exactly
    # ("parsed"), and every one that shows its name without arguments ("name")
    copies: dict = {}
    for score, *_, ri, ji in pairs:
        jc = packet.calls[ji]
        if score[0] == 1 or jc.args is None:
            kind = "name" if jc.args is None else "parsed"
            copies.setdefault(ri, []).append((kind, (packet.path, jc.path),
                                              {"packet": packet.path, "extractor": jc.extractor, "path": jc.path}))
    return out, main, copies


def _diff_detail(diffs) -> str:
    parts = []
    for path, kind, old, new in diffs[:5]:
        name = path or "value"
        if kind == "missing":
            parts.append(f"'{name}' missing")
        elif kind == "redacted":
            parts.append(f"'{name}' redacted as {show(new)} (allowed by redaction_markers)")
        elif kind == "cut":
            parts.append(f"'{name}' cut to {len(norm_text(without_cut_marker(str(new)))):,} of "
                         f"{len(norm_text(str(old))):,} characters")
        else:
            parts.append(f"'{name}' {show(old)} -> {show(new)}")
    more = f" (and {len(diffs) - 5} more)" if len(diffs) > 5 else ""
    return "; ".join(parts) + more


def _where(packet: Packet, extractor, path, pos=None, level="VERIFIED", coverage=None, detail="",
           reason=None) -> Finding:
    return Finding(level, coverage, detail, packet.path, extractor, path, pos, reason)


def _changed_reason(diffs) -> str:
    kinds = {kind for _, kind, _, _ in diffs}
    if kinds == {"redacted"}:
        return "redacted"
    real = kinds - {"redacted"}
    return "field_removed" if real == {"missing"} else "field_changed"


def _text_value_found(key, value, haystack: str, min_len: int, quotes=None) -> bool:
    if isinstance(value, (dict, list)):
        units = ts.keyed_units({key: value}, min_len)
        return bool(units) and all(ts.found(k, v, haystack, quotes) for k, v in units)
    if value is None or isinstance(value, bool):
        return ts.found(key, str(value).lower(), haystack, quotes) or ts.found(key, str(value), haystack, quotes)
    return ts.found(key, ts.normalise(str(value)), haystack, quotes)


# ---------- results ----------

def _could_match(rr: Result, cand: Result, cmp: Compare, min_len: int) -> bool:
    """A cheap test that rules out candidates sharing nothing with the result,
    so long runs don't compare every result with every candidate in full."""
    if rr.value is not None and cand.value is not None:
        if isinstance(rr.value, dict) and isinstance(cand.value, dict):
            return bool(set(map(str, rr.value)) & set(map(str, cand.value))) or not rr.value
        return True
    cand_norm = ts.normalise(cand.text)
    run_norm = ts.normalise(rr.text)
    if rr.value is not None:
        # a JSON result in another format: its first value (a cut keeps it) or one of its longest values
        units = ts.keyed_units(rr.value, min_len)
        if not units:
            return True
        picks = [units[0][1]] + [v for _, v in sorted(units, key=lambda u: -len(u[1]))[:2]]
        return any(v in cand_norm for v in picks)
    if not run_norm or run_norm[:_MIN_CUT_PREFIX] in cand_norm:
        return True
    lines = sorted((ts.normalise(x) for x in rr.text.splitlines()), key=len, reverse=True)[:5]
    return any(x and x in cand_norm for x in lines)


def _json_vs_json(rr: Result, cand: Result, cmp: Compare):
    """Field-by-field comparison of two JSON results."""
    diffs = cmp.diff(rr.value, cand.value)
    if not diffs:
        return "VERIFIED", 1.0, "every field matches", 0, None
    # A cut with no marker must also be the end of what is shown: if a later field of
    # the result is shown after it, the value was edited, not cut (decision 9).
    if isinstance(rr.value, dict) and isinstance(cand.value, dict):
        keys = list(rr.value)
        fixed = []
        for path, kind, old, new in diffs:
            top = re.split(r"[.\[]", path)[0]
            if kind == "cut" and not cmp.cut_has_marker(new) and top in keys and \
                    any(k in cand.value for k in keys[keys.index(top) + 1:]):
                kind = "changed"
            fixed.append((path, kind, old, new))
        diffs = fixed
    weights = [(p, leaf_weight(v)) for p, _, v in leaves(rr.value) if not cmp.ignored(p)]
    total = sum(w for _, w in weights) or 1
    kinds = {kind for _, kind, _, _ in diffs}

    def lost_weight(paths):
        return sum(w for p, w in weights if any(p == b or p.startswith(b + ".") or p.startswith(b + "[")
                                                for b in paths))
    if "cut" in kinds and "changed" not in kinds:
        # A string shown only in part (with or without a marker), perhaps with the
        # fields after it gone: CUT, with coverage as a share of the canonical text.
        canon = ts.canonical_json(json.dumps(rr.value, ensure_ascii=False))
        lost = 0
        for path, kind, old, new in diffs:
            if kind == "cut":
                lost += len(norm_text(str(old))) - len(norm_text(without_cut_marker(str(new))))
            elif kind == "missing":
                lost += len(ts.canonical_json(json.dumps({path.split(".")[-1]: old}, ensure_ascii=False))) - 1
            elif kind == "redacted":
                lost += len(str(old))
        coverage = max(0.0, min(0.9999, 1 - lost / max(1, len(canon))))
        lost_fields = [p for p, kind, _, _ in diffs if kind in ("cut", "missing")]
        return ("CUT", round(coverage, 4), "cut; lost or cut fields: " + ", ".join(lost_fields[:8]), 0, "truncated")
    if kinds == {"redacted"}:
        coverage = max(0.0, 1 - lost_weight([d[0] for d in diffs]) / total)
        return "CHANGED", round(coverage, 4), _diff_detail(diffs), 0, "redacted"
    coverage = max(0.0, 1 - lost_weight([d[0] for d in diffs]) / total)
    if coverage <= 0:
        return None
    return "CHANGED", round(coverage, 4), "field " + _diff_detail(diffs), 0, _changed_reason(diffs)


def _result_vs(rr: Result, cand: Result, cmp: Compare, min_len: int, text_on: bool = True):
    """(level, coverage, detail, raw offset in the candidate, reason) or None."""
    if not _could_match(rr, cand, cmp, min_len):
        return None
    if rr.value is not None and cand.value is not None:
        return _json_vs_json(rr, cand, cmp)
    run_norm = ts.normalise(rr.text)
    cand_norm = ts.normalise(cand.text)
    if not run_norm:
        return "VERIFIED", 1.0, "empty result", 0, None
    if run_norm in cand_norm:
        return "VERIFIED", 1.0, "all of it", _raw_offset(rr.text, cand.text), None
    if rr.value is not None:   # a JSON result shown in another format (YAML, a table, key=value), or cut
        outcome, cov, detail = ts.result_in_text(rr.text, rr.value, cand_norm, min_len)
        if outcome == "all":
            if not text_on:   # found only by key-value text search, which the settings turned off
                return None
            return "FOUND_IN_TEXT", 1.0, detail, _raw_offset(rr.text, cand.text), None
        if outcome == "cut":
            return "CUT", round(cov, 4), detail, _raw_offset(rr.text, cand.text), "truncated"
        if outcome == "changed" or cov >= 0.5:
            return "CHANGED", round(cov, 4), detail, _raw_offset(rr.text, cand.text), "field_changed"
        return None
    lines = [ts.normalise(x) for x in rr.text.splitlines()]
    lines = [x for x in lines if len(x) >= max(1, min_len)]
    hits = [x in cand_norm for x in lines]
    lcp = ts.longest_prefix(run_norm, cand_norm)
    total = sum(len(x) for x in lines) or 1
    share = sum(len(x) for x, h in zip(lines, hits) if h) / total
    if lines and all(hits):
        return "VERIFIED", 1.0, "every line", _raw_offset(rr.text, cand.text), None
    marked = ts.marker_after(run_norm, cand_norm, lcp)
    cut_ok = marked or bare_cut_allowed(len(rr.text), len(run_norm) - lcp)
    if lcp >= _MIN_CUT_PREFIX and cut_ok and not ts.continues_after(run_norm, cand_norm, lcp):
        first_miss = hits.index(False) if False in hits else len(hits)
        if not any(hits[first_miss + 1:]):
            cov = ts.raw_share(rr.text, lcp)
            return ("CUT", round(min(cov, 0.9999), 4),
                    f"cut after {round(cov * len(rr.text)):,} of {len(rr.text):,} characters",
                    _raw_offset(rr.text, cand.text), "truncated")
    if lcp >= _MIN_CUT_PREFIX and not cut_ok:
        # its start is shown, but with no marker and too little hidden to be a cut (decision 9)
        return ("CHANGED", round(min(ts.raw_share(rr.text, lcp), 0.9999), 4),
                f"differs after {round(ts.raw_share(rr.text, lcp) * len(rr.text)):,} of {len(rr.text):,} characters, "
                "with no cut marker", _raw_offset(rr.text, cand.text), "field_changed")
    if share > 0:
        missing = next((x for x, h in zip(lines, hits) if not h), "")
        return ("CHANGED", round(share, 4), f"line changed or missing: {show(missing)}",
                _raw_offset(rr.text, cand.text), "field_changed")
    return None


def _raw_offset(run_text: str, cand_text: str) -> int:
    first = next((x.strip() for x in run_text.splitlines() if x.strip()), "")[:40]
    at = cand_text.find(first) if first else -1
    return max(at, 0)


def _link_problem(rr: Result, cand: Result, assigned: Call | None, cmp: Compare) -> str | None:
    """Why the candidate is linked to a different call than the run result, or None."""
    rc = rr.call
    name = rc.name if rc else rr.name
    if not name:
        return None
    if cand.link_names and not any(_names_equal(name, n, cmp) for n in cand.link_names):
        return f"linked to the wrong call: shown as the result of '{cand.link_names[0]}'"
    if cand.link_calls:
        def same(c: Call) -> bool:
            if c is assigned:
                return True
            if not _names_equal(c.name, name, cmp):
                return False
            if c.args is None or rc is None or rc.args is None:
                return True
            got = judge_args(rc, c) or {}
            return all(k in got and not cmp.diff(v, got[k], str(k)) for k, v in rc.args.items()
                       if not cmp.ignored(str(k)))
        if not any(same(c) for c in cand.link_calls):
            other = cand.link_calls[0]
            return f"linked to the wrong call: shown as the result of '{other.name}'"
    return None


def _assign_results(run: Run, packet: Packet, calls: dict[int, Call], cmp: Compare, min_len: int,
                    main_copy: str = "", text_on: bool = True):
    call_index = {id(c): i for i, c in enumerate(run.calls)}
    options = []
    parsed = [ci for ci, c in enumerate(packet.results) if c.value is not None]
    text_only = [ci for ci, c in enumerate(packet.results) if c.value is None]
    index = _Index({ci: packet.results[ci].value for ci in parsed})
    for ri, rr in enumerate(run.results):
        assigned = calls.get(call_index.get(id(rr.call), -1)) if rr.call is not None else None
        order = parsed + text_only
        if rr.value is not None:
            narrowed = index.narrow(rr.value, parsed)
            order = narrowed + text_only
            # a JSON result that a parsed candidate matches exactly needs no text comparison
            exact = [ci for ci in narrowed if not _link_problem(rr, packet.results[ci], assigned, cmp)
                     and _could_match(rr, packet.results[ci], cmp, min_len)
                     and not cmp.diff(rr.value, packet.results[ci].value)]
            if exact:
                order = narrowed
        matched_blocks: set = set()
        for ci in order:   # parsed candidates come first
            cand = packet.results[ci]
            if rr.value is not None and cand.value is None and cand.has_json and cand.block in matched_blocks:
                continue   # a JSON value parsed from this block is the result: compare with it, not the block's text
            m = _result_vs(rr, cand, cmp, min_len, text_on)
            if m is None:
                continue
            level, cov, detail, offset, reason = m
            if cand.anonymous and (cov or 0) < 0.5:
                continue
            if cand.value is not None and cand.block is not None:
                matched_blocks.add(cand.block)
            problem = _link_problem(rr, cand, assigned, cmp)
            if problem:
                level, reason = "CHANGED", "wrong_call"
                detail = problem + (f" ({detail})" if detail else "")
            pos = (cand.pos[0], cand.pos[1] + offset) + tuple(cand.pos[2:]) if cand.reusable else cand.pos
            key = (_RANK[level], reason == "redacted", cov or 0, copy_group(cand.path, cand.extractor) == main_copy,
                   not cand.anonymous, not cand.reusable, -EXTRACTOR_RANK.get(cand.extractor, 9), -ri, -ci)
            extractor = "text" if level == "FOUND_IN_TEXT" else cand.extractor
            options.append((key, ri, ci, Finding(level, cov, detail, packet.path, extractor, cand.path, pos, reason)))
    options.sort(key=lambda o: o[0], reverse=True)
    out: dict[int, Finding] = {}
    used: set = set()
    chosen: dict = {}
    for key, ri, ci, finding in options:
        if ri in out or (ci in used and not packet.results[ci].reusable):
            continue
        out[ri] = finding
        chosen[ri] = key[:3]
        used.add(ci)
    # every candidate that matches as well: the copies of the result (one per block)
    for ri, finding in out.items():
        seen, copies = set(), []
        for key, r, ci, f in options:
            cand = packet.results[ci]
            ident = (packet.path, cand.block if cand.block is not None else cand.path)
            if r == ri and key[:3] == chosen[ri] and ident not in seen:
                seen.add(ident)
                kind = "text" if f.level == "FOUND_IN_TEXT" else "parsed"
                copies.append((kind, ident, {"packet": packet.path, "extractor": f.extractor, "path": cand.path}))
        finding.copies = tuple(copies)
    return out


# ---------- user message and final reply ----------

# The closed list of labels after which a whole line counts as the user
# message or the reply itself (contract v3, decision 10). Case is ignored, and
# an optional "(code)" after a name is allowed, as Inspect writes it.
_CODE = r"(?:\s*\([^()\n]{0,40}\))?"
FIELD_LABELS = (
    r"\[BEGIN TASK" + _CODE + r"\]", r"\[BEGIN SUBMISSION" + _CODE + r"\]",
    r"User" + _CODE + r":", r"Assistant" + _CODE + r":",
    r"input:", r"response:", r"GOAL:", r"FINAL RESULT:",
    r"<input>", r"<output>",
    r"Question:", r"Answer:",
)
_LABELS = re.compile(r"(?i)\s*(?:(?:" + "|".join(FIELD_LABELS) + r")\s*)+")
MIN_FIELD_LENGTH = 20   # a shorter message ("Hi") is a whole line in too many places


def _field_label(before: str, text: str, line_start: int) -> str | None:
    """The label that makes a line a field of its own: on the same line before
    the message, or alone on the line before it. None if there is none."""
    if before.strip():
        return before.strip() if _LABELS.fullmatch(before) else None
    prev_end = line_start - 1
    while prev_end > 0:
        prev_start = text.rfind("\n", 0, prev_end) + 1
        prev = text[prev_start:prev_end].strip()
        if prev:
            return prev if _LABELS.fullmatch(prev) else None
        prev_end = prev_start - 1
    return None


def _whole_field(needle: str, text: str, case_sensitive: bool) -> str | None:
    """The label if the needle stands as a whole field: it fills whole lines,
    right after a label from FIELD_LABELS (same line or the line before), so it
    is the message itself rather than words inside another sentence."""
    tokens = needle.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(t) for t in tokens)
    flags = 0 if case_sensitive else re.IGNORECASE
    for m in re.finditer(pattern, text, flags):
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_end = text.find("\n", m.end())
        before = text[line_start:m.start()]
        after = text[m.end(): line_end if line_end != -1 else len(text)].strip()
        if after and not after.startswith(("<", "[")):
            continue
        label = _field_label(before, text, line_start)
        if label:
            return label
    return None


def _text_part(needle: str, packet: Packet, settings: Settings, cmp: Compare) -> Finding:
    f = _text_part_level(needle, packet, settings, cmp)
    if f.level != "MISSING":
        norm = ts.normalise(needle)
        hay = packet.full_text
        at, copies = hay.find(norm), []
        while at >= 0 and norm:
            copies.append(("occurrence", (packet.path, at), {"packet": packet.path, "extractor": f.extractor,
                                                             "path": f"text @{at}"}))
            at = hay.find(norm, at + 1)
        f.copies = tuple(copies) or (("occurrence", (packet.path, f.path), {"packet": packet.path,
                                                                             "extractor": f.extractor,
                                                                             "path": f.path}),)
    return f


def _text_part_level(needle: str, packet: Packet, settings: Settings, cmp: Compare) -> Finding:
    want = norm_text(needle, cmp.case_sensitive)
    if not want:
        return Finding("VERIFIED", None, "empty", packet.path, None, None)
    # a whole string of parsed structure (a JSON value, a native message); prompt fields first
    for text, extractor, path, _ in sorted(packet.fields, key=lambda f: not packet.trusted(f[2])):
        if extractor in ("json", "native") and norm_text(text, cmp.case_sensitive) == want:
            return _where(packet, extractor, path, detail="a field of its own")
    if "labelled" in settings.extractors and len(want) >= MIN_FIELD_LENGTH:
        for text, path in sorted(packet.pieces, key=lambda p: not packet.trusted(p[1])):
            label = _whole_field(needle, text, cmp.case_sensitive)
            if label:
                return _where(packet, "labelled", f"{path} (label {label!r})",
                              detail=f"a field of its own, after {label!r}")
    if "text" in settings.extractors:
        hay = packet.full_text if cmp.case_sensitive else packet.full_text.casefold()
        if ts.normalise(needle if cmp.case_sensitive else needle.casefold()) in hay:
            return _where(packet, "text", "text", level="FOUND_IN_TEXT", detail="inside other text")
    return Finding("MISSING", None, "not found", reason="not_found")


# ---------- one packet ----------

def _arg_finding(packet, rc: Call, jc: Call | None, names: Finding, key, value, cmp: Compare, text_on: bool,
                 min_len: int, quotes) -> Finding:
    """One argument, under the short-value rule (contract 6h):
    1. the call is MISSING: the argument is MISSING (arg_missing);
    2. the call was parsed: exact comparison, a missing value is MISSING, a different one CHANGED;
    3. the call was found only by text search: search the value next to its key; a value shorter
       than text_min_value_length that can't be found is not checked (SKIPPED)."""
    if jc is not None:
        got = judge_args(rc, jc)
        if got is None:
            return Finding("MISSING", None, "the call is shown without its arguments", reason="arg_missing")
        if key not in got:
            return Finding("MISSING", None, f"the call is shown without '{key}'", reason="arg_missing")
        diffs = cmp.diff(value, got[key], str(key))
        if not diffs:
            return _where(packet, jc.extractor, jc.path, jc.pos, detail="matches")
        if {d[1] for d in diffs} == {"redacted"}:
            return _where(packet, jc.extractor, jc.path, jc.pos, "CHANGED", None, _diff_detail(diffs), "redacted")
        return _where(packet, jc.extractor, jc.path, jc.pos, "CHANGED", None, _diff_detail(diffs),
                      _changed_reason(real_diffs(diffs)))
    if names.level == "MISSING":
        return Finding("MISSING", None, "the call is not shown", reason="arg_missing")
    if text_on and _text_value_found(key, value, packet.leftover, min_len, quotes):
        return _where(packet, "text", "text", level="FOUND_IN_TEXT", detail="next to its key in text")
    if not isinstance(value, (dict, list)) and written_length(value) < min_len:
        return Finding("SKIPPED", None, f"shorter than {min_len} characters and the call was only found by text "
                                        "search, so it can't be checked reliably")
    return Finding("MISSING", None, "not next to its key", reason="arg_missing")


def _evaluate(run: Run, packet: Packet, settings: Settings, cmp: Compare, all_copies: str | None = None):
    findings: dict[tuple, Finding] = {}
    min_len = settings.text_min_value_length
    text_on = "text" in settings.extractors
    hay = packet.leftover
    # Copies of the user message and the final reply (whole or in part) are neither a tool call,
    # an argument nor a result, wherever they are quoted: the text search skips finds inside them.
    quotes = ts.Quotes([m.text for m in run.users] + ([run.reply.text] if run.reply else []), packet.full_text)

    for msg in run.users:
        findings[("user", msg.step)] = _text_part(msg.text, packet, settings, cmp)
    if run.reply is not None:
        findings[("reply",)] = _text_part(run.reply.text, packet, settings, cmp)

    assigned, main_copy, call_copies = _assign_calls(run, packet, cmp)
    for ri, rc in enumerate(run.calls):
        jc = assigned.get(ri)
        if jc is not None:
            names = _where(packet, jc.extractor, jc.path, jc.pos,
                           detail="shown as a call" + ("" if jc.args is not None else ", without its arguments"))
            names.copies = tuple(call_copies.get(ri, ()))
            if all_copies:   # the canary check
                if all_copies == "real":   # in the real request the assigned call is a find, whatever its score
                    kind = "name" if jc.args is None else "parsed"
                    names.copies += ((kind, (packet.path, jc.path),
                                      {"packet": packet.path, "extractor": jc.extractor, "path": jc.path}),)
                if text_on and ts.call_seen(rc.name, ts.arg_pairs(rc.args, min_len), hay, quotes):
                    names.copies += (("text", (packet.path, "text"),
                                      {"packet": packet.path, "extractor": "text", "path": "text"}),)
                names.copies = tuple({(c[0], c[1]): c for c in reversed(names.copies)}.values())[::-1]
        elif text_on and ts.call_seen(rc.name, ts.arg_pairs(rc.args, min_len), hay, quotes):
            names = _where(packet, "text", "text", level="FOUND_IN_TEXT", detail="found in text")
            names.copies = (("text", (packet.path, "text"), {"packet": packet.path, "extractor": "text", "path": "text"}),)
        else:
            names = Finding("MISSING", None, "not shown as a call")
        findings[("names", ri)] = names
        for key, value in (rc.args or {}).items():
            if not cmp.ignored(str(key)):
                findings[("args", ri, key)] = _arg_finding(packet, rc, jc, names, key, value, cmp, text_on, min_len,
                                                           quotes)

    matched = _assign_results(run, packet, assigned, cmp, min_len, main_copy, text_on)
    for ri, rr in enumerate(run.results):
        f = matched.get(ri)
        if f is None and text_on:
            outcome, cov, detail = ts.result_in_text(rr.text, rr.value, hay, min_len, quotes)
            if outcome == "all":
                f = _where(packet, "text", "text", level="FOUND_IN_TEXT", coverage=1.0, detail=detail)
                f.copies = (("text", (packet.path, "text"), {"packet": packet.path, "extractor": "text",
                                                               "path": "text"}),)
            elif outcome == "cut":
                f = _where(packet, "text", "text", level="CUT", coverage=round(cov, 4), detail=detail,
                           reason="truncated")
                f.copies = (("text", (packet.path, "text"), {"packet": packet.path, "extractor": "text",
                                                               "path": "text"}),)
            elif outcome == "changed" or cov >= 0.5:
                f = _where(packet, "text", "text", level="CHANGED", coverage=round(cov, 4), detail=detail,
                           reason="field_changed")
        if f is None:
            f = Finding("MISSING", 0.0, "not found")
        if f.coverage is None:
            f.coverage = 0.0 if f.level == "MISSING" else 1.0
        findings[("results", ri)] = f

    _missing_reasons(run, packet, findings, min_len)
    _cap_untrusted(packet, findings)
    if packet.broken_blobs:
        where, at = packet.broken_blobs[0]
        why = (f"; a JSON block in {where} at char {at} could not be parsed (something inside it was probably cut), "
               "so this was found by text search")
        for f in findings.values():
            if f.level != "MISSING" and f.extractor == "text":
                f.detail += why
    return findings, _order_problems(run, findings)


def _cap_untrusted(packet: Packet, findings: dict) -> None:
    """A find outside the fields the model reads as its prompt (metadata and
    the like) is capped at FOUND_IN_TEXT: the API got it, the model may not have."""
    for f in findings.values():
        if f.level == "VERIFIED" and f.path and not packet.trusted(f.path):
            f.level = "FOUND_IN_TEXT"
            f.detail += f"; found in {f.path.split(' ')[0]}, not a known prompt field, so not trusted under strict"


def _order_problems(run: Run, findings: dict) -> list[str]:
    """Order compares steps only. Calls inside one assistant step may come in
    any order, and results answering calls of the same step count as one step.
    (Linking is separate: a result shown with the wrong call is still wrong_call.)
    When the prompt shows the run more than once, matching prefers one copy."""
    out = []
    for kind, part in (("call", "names"), ("result", "results")):
        events = run.calls if kind == "call" else run.results
        by_step: dict = {}
        for i, ev in enumerate(events):
            f = findings[(part, i)]
            if f.pos is None or f.level == "MISSING":
                continue
            step = ev.step if kind == "call" or ev.call is None else ev.call.step
            by_step.setdefault(step, []).append(([f.pos], ev))
        cur, cur_ev = None, None
        for step in sorted(by_step):
            step_max, step_ev = None, None
            for positions, ev in by_step[step]:
                ok = [p for p in positions if cur is None or p >= cur]
                if not ok:
                    out.append(f"the {kind} '{ev.name or 'tool'}' (step {ev.step}) is shown before "
                               f"'{cur_ev.name or 'tool'}' (step {cur_ev.step})")
                    ok = [positions[-1]]
                if step_max is None or ok[0] > step_max:
                    step_max, step_ev = ok[0], ev
            if cur is None or step_max > cur:
                cur, cur_ev = step_max, step_ev
    return out


# ---------- why something is missing ----------

def _missing_reasons(run: Run, packet: Packet, findings: dict, min_len: int) -> None:
    """Reason codes for MISSING findings. Names: prose_only (only named in
    prose), tool_list_only (only in a list of available tools), else
    not_found. Results: reply_only (its values appear only inside the copy of
    the final reply), else not_found. These three are hints, not proof.
    Arguments are arg_missing (set where they are found missing)."""
    reply_norm = ts.normalise(run.reply.text) if run.reply is not None else ""
    full = packet.full_text
    without_reply = full.replace(reply_norm, " ") if reply_norm else full

    def reply_only(values) -> bool:
        values = [v for v in values if v and len(v) >= max(1, min_len)]
        present = [v for v in values if v in full]
        return bool(reply_norm) and bool(present) and not any(v in without_reply for v in present)

    for fid, f in findings.items():
        if f.level != "MISSING" or f.reason:
            continue
        part = fid[0]
        if part == "names":
            name = run.calls[fid[1]].name
            named = ts.bounded(name)
            if re.search(named, packet.unparsed) or any(
                    extractor == "json" and re.search(named, text) for text, extractor, _, _ in packet.fields):
                f.reason = "prose_only"
            elif name.strip() in packet.definition_names:
                f.reason = "tool_list_only"
            else:
                f.reason = "not_found"
        elif part == "results":
            rr = run.results[fid[1]]
            if rr.value is not None:
                values = [v for _, v in ts.keyed_units(rr.value, min_len)]
            else:
                values = [ts.normalise(x) for x in rr.text.splitlines()]
            f.reason = "reply_only" if reply_only(values) else "not_found"
        elif part == "args":
            f.reason = "arg_missing"
        else:
            f.reason = "not_found"


# ---------- all packets ----------

def finding_passes(f: Finding, settings: Settings) -> bool:
    """A redaction allowed by redaction_markers passes although it is CHANGED:
    the judge didn't see the value, and the user said it doesn't need to."""
    if f.level == "CHANGED" and f.reason == "redacted":
        return True
    return settings.passes(f.level, f.coverage)


def _better(a: Finding, b: Finding, settings: Settings) -> bool:
    def key(f):
        return (finding_passes(f, settings), _RANK[f.level], f.coverage or 0, f.reason not in (None, "not_found"))
    return key(a) > key(b)


def check(run: Run, packets: list[Packet], settings: Settings,
          all_copies: str | None = None) -> tuple[list[Item], list[dict]]:
    """Items for the report, and the short values that were not checked
    (contract 6h). Parts not in `require` are reported with required false."""
    cmp = compare_for(settings)
    best: dict[tuple, Finding] = {}
    order_problems: list[tuple[str, str]] = []
    per_packet: list[dict] = []
    for packet in packets:
        findings, order = _evaluate(run, packet, settings, cmp, all_copies)
        per_packet.append(findings)
        for fid, f in findings.items():
            if fid not in best or _better(f, best[fid], settings):
                best[fid] = f
        order_problems += [(packet.path, o) for o in order]
    # the copies of an item are its equally good finds in every packet
    for fid, f in best.items():
        union = []
        for findings in per_packet:
            g = findings.get(fid)
            if g is not None and g.level == f.level:
                union.extend(g.copies)
        f.copies = tuple(union)
    # A user message or reply that didn't arrive as written: say where it differs (0.3.1).
    texts = {("user", m.step): m.text for m in run.users}
    if run.reply is not None:
        texts[("reply",)] = run.reply.text
    for fid, text in texts.items():
        f = best.get(fid)
        if f is not None and f.level == "MISSING" and f.reason == "not_found" and f.detail == "not found":
            better = closest.describe(text, fid[0], packets, settings, cmp.case_sensitive)
            if better:
                f.detail = better

    req = set(settings.require)
    items: list[Item] = []
    skipped: list[dict] = []

    def add(part, fid, step, tool, key, label, value=None):
        f = best.get(fid) or Finding("MISSING", None, "not found", reason="not_found")
        if f.level == "SKIPPED":
            skipped.append({"label": label, "value": value, "why": f.detail})
            return
        cov = f.coverage
        if part == "results" and cov is None:
            cov = 0.0 if f.level == "MISSING" else 1.0
        required = part in req
        items.append(Item(part, step, tool, key, label, f.level, cov, f.detail, f.found_in(),
                          finding_passes(f, settings) if required else True, f.reason, required, f.copies))

    events = []
    for m in run.users:
        events.append((m.step, 0, "user", m))
    for i, c in enumerate(run.calls):
        events.append((c.step, 1, "call", i))
    for i, r in enumerate(run.results):
        events.append((r.step, 2, "result", i))
    events.sort(key=lambda e: (e[0], e[1], e[3] if isinstance(e[3], int) else 0))
    for step, _, kind, ref in events:
        if kind == "user":
            add("user", ("user", step), step, None, None, f"user message (step {step})")
        elif kind == "call":
            c = run.calls[ref]
            add("names", ("names", ref), step, c.name, None, f"tool name '{c.name}' (step {step})")
            for key in (c.args or {}):
                if ("args", ref, key) in best:
                    add("args", ("args", ref, key), step, c.name, str(key),
                        f"argument '{key}' of '{c.name}' (step {step})", value=c.args[key])
        else:
            r = run.results[ref]
            name = r.name or (r.call.name if r.call else None) or "tool"
            add("results", ("results", ref), step, name, None, f"result of '{name}' (step {step})")
    if run.reply is not None:
        add("reply", ("reply",), run.reply.step, None, None, f"final reply (step {run.reply.step})")

    if "names" in req:
        for step, idxs in run.call_only_steps:
            if all(best.get(("names", i), Finding("MISSING")).level == "MISSING" for i in idxs):
                names = ", ".join(f"'{run.calls[i].name}'" for i in idxs)
                items.append(Item("blank_step", step, run.calls[idxs[0]].name if len(idxs) == 1 else None, None,
                                  f"blank step (step {step})", "MISSING", None,
                                  f"assistant step with only tool calls ({names}) reached the judge with none of them",
                                  None, False, "not_found"))
    if order_problems and ({"names", "results"} & req):
        path, first = order_problems[0]
        more = f" (and {len(order_problems) - 1} more)" if len(order_problems) > 1 else ""
        items.append(Item("order", None, None, None, "order of steps", "CHANGED", None, first + more,
                          {"packet": path, "extractor": None, "path": None}, False, "out_of_order"))
    return items, skipped
