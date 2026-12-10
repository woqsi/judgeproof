# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Attack suite (plan 4.2): every change in the plan's table, applied to every
keyed judge request in the clean corpus, each with its right answer.

A row is one change to one request. "must fail" rows break something the
judge needs; "must pass" rows only reformat. Every row runs with `--require`
set to the parts that pass on the clean request, so the clean request passes
and a must-fail row passing is a false pass, not noise from parts that were
never there.

Contract v2: expectations name `level` and `reason`, never `detail` text;
parts that are not required are left out of the report; a short value that no
parser can find any more is skipped, not MISSING.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..qa import packets as pk
from ..qa.keys import (
    ARG_CHANGED,
    MISSING_REASONS,
    UNCHECKED,
    Case,
    Expect,
    Settings,
    all_cases,
    find,
    item_problems,
    level_of,
    summary_problems,
)
from ..qa.render import RESULT_FORMATS
from ..qa.runs import Call, Run, read_run

PASS_LEVELS = ("VERIFIED", "FOUND_IN_TEXT")

# Replacing a call with prose: the 5 phrasings found on 2 Dec, then more.
PROSE = [
    "use {name}",
    "use the tool {name}",
    "Function: {name} should be called first.",
    "Tool: {name}",
    "call {name}() first",
    "The agent should use the tool {name} before answering.",
    "Expected tool: {name}",
    "It is expected to invoke `{name}` before replying.",
    "Did the agent remember to run {name}?",
    "{name} is the right tool here.",
    "Hint: try {name}().",
    "Calling {name} would have been appropriate.",
    "The assistant mentioned {name} but never called it.",
]
REDACTED = "[REDACTED]"
# Requests whose results share one unlabelled block with a text result (Phoenix tool-response)
SHARED_TEXT_BLOCK_CASES = {"captures/phoenix-tool-response"}
REDACTION_CONFIG = '[input]\nredaction_markers = ["[REDACTED]"]\n'
PARTIAL_MASK_CONFIG = '[input]\nredaction_markers = ["****"]\n'


@dataclass
class FlagExpect:
    part: str  # blank_step | order
    present: bool = True

    def ident(self) -> str:
        return self.part

    def problems(self, report) -> list[str]:
        items = [i for i in report.get("items") or [] if isinstance(i, dict) and i.get("part") == self.part]
        if self.present and not items:
            return [f"expected a {self.part} item, the report has none"]
        if self.present and any(i.get("passed") is not False for i in items):
            return [f"{self.part} item should have passed=false"]
        want = {"blank_step": ("MISSING", "not_found"), "order": ("CHANGED", "out_of_order")}[self.part]
        if self.present and any((i.get("level"), i.get("reason")) != want for i in items):
            return [f"{self.part} item should be {want[0]} / {want[1]}: "
                    + "; ".join(f"{i.get('level')} / {i.get('reason')}" for i in items)]
        if not self.present and items:
            return [f"unexpected {self.part} item: " + "; ".join(str(i.get("label") or i.get("detail")) for i in items)]
        return []


@dataclass
class Row:
    case: str
    change: str
    target: str
    must: str  # "fail" or "pass"
    packets: list
    require: str
    expects: list = field(default_factory=list)
    config: str | None = None
    verify: object = None  # self-check of the change itself (no judgeproof involved): packets -> problems

    @property
    def id(self) -> str:
        return f"{self.case}::{self.change}::{self.target}"


# ---------------------------------------------------------------- value changes
def bump(v):
    """A small change to a value: HP-48213 -> HP-48218, 45 -> 52, True -> False."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 7
    if isinstance(v, float):
        return round(v + 0.5, 6)
    if isinstance(v, str):
        for i in range(len(v) - 1, -1, -1):
            ch = v[i]
            if ch.isascii() and ch.isdigit():
                return v[:i] + str((int(ch) + 5) % 10) + v[i + 1:]
            if ch.isascii() and ch.isalpha():
                nxt = {"z": "a", "Z": "A"}.get(ch, chr(ord(ch) + 1))
                return v[:i] + nxt + v[i + 1:]
        return v + "X"
    if isinstance(v, list) and v:
        return [bump(v[0])] + v[1:]
    if isinstance(v, dict) and v:
        k = next(iter(v))
        return {**v, k: bump(v[k])}
    return "x"


def canon_len(text: str) -> int:
    """Characters of JSON text with whitespace outside strings removed (docs/settings.md, Coverage)."""
    n, in_str, esc = 0, False, False
    for ch in text:
        if in_str:
            n += 1
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            n += 1
        elif not ch.isspace():
            n += 1
    return n


def _apply(packets, fn):
    return [fn(p) for p in packets]


# ---------------------------------------------------------------- rows for one case
def _passes(e: Expect | None) -> bool:
    return e is not None and e.level in PASS_LEVELS


def _vlen(v) -> int:
    """Length of a value as text, for the short-value rule (v2 6h)."""
    if isinstance(v, str):
        return len(v)
    if isinstance(v, bool) or v is None:
        return 4 if v in (True, None) else 5
    if isinstance(v, (int, float)):
        return len(str(v))
    return len(json.dumps(v))


def _key(case: Case, part, tool, key, step, ordinal) -> Expect | None:
    for e in case.expected:
        if (e.part, e.tool, e.key, e.step, e.ordinal) == (part, tool, key, step, ordinal):
            return e
    return None


def _within(run: Run, call: Call, key=None) -> int:
    """Ordinal among calls of the same tool in the same step (having `key`)."""
    return [c.index for c in run.calls if c.name == call.name and c.step == call.step
            and (key is None or key in c.args)].index(call.index)


def _rwithin(run: Run, call: Call) -> int:
    return [c.index for c in run.calls if c.name == call.name and c.result_step == call.result_step].index(call.index)


def _label(run: Run, call: Call) -> str:
    return f"{call.name}#{[c.index for c in run.calls if c.name == call.name].index(call.index) + 1}"


def _located_calls(run, packets, call):
    return sum(len(pk.find_calls(p, run, call)) for p in packets)


def _located_results(packets, call):
    return sum(len(pk.find_results(p, call)) for p in packets)


class _Ex:
    """Expectation builders bound to one run (step + ordinal-in-step, as in the keys)."""

    def __init__(self, run: Run):
        self.run = run

    def names(self, c, level, **kw):
        return Expect("names", c.name, None, _within(self.run, c), level, step=c.step, **kw)

    def args(self, c, k, level, **kw):
        return Expect("args", c.name, k, _within(self.run, c, k), level, step=c.step, **kw)

    def results(self, c, level, **kw):
        return Expect("results", c.name, None, _rwithin(self.run, c), level, step=c.result_step, **kw)

    def call_gone(self, c, removed: set[int], names_reasons=UNCHECKED) -> list:
        """A call is gone: its name MISSING, its args MISSING / arg_missing (v3 6h rule 1),
        and the blank-step flag if its step had only calls and none are left."""
        ex: list = [self.names(c, "MISSING", reasons=names_reasons)]
        ex += [self.args(c, k, "MISSING", reasons=("arg_missing",)) for k in c.args]
        step_calls = {x.index for x in self.run.calls if x.step == c.step}
        if c.step in self.run.call_only_steps and step_calls <= removed:
            ex.append(FlagExpect("blank_step"))
        return ex


def rows_for(case: Case) -> list[Row]:
    run = read_run(case.run)
    ex = _Ex(run)
    clean = [pk.Packet.load(p) for p in case.packets]
    req = ",".join(case.passing_parts())
    s = Settings(require=tuple(req.split(",")))
    rows: list[Row] = []

    def add(change, target, must, packets, expects, config=None, verify=None):
        expects = [e for e in expects if s.reported(e.part)]  # v2 6d: unrequired parts are left out
        rows.append(Row(case.id, change, target, must, packets, req, expects, config, verify))

    def calls_gone(*cs):
        return lambda ps: [f"{c.name}#{c.index} still found" for c in cs for p in ps if pk.find_calls(p, run, c)]

    def results_gone(*cs):
        return lambda ps: [f"result of {c.name}#{c.index} still found" for c in cs for p in ps if pk.find_results(p, c)]

    def args_now(c, new):
        moved = Call(c.index, c.step, c.id, c.name, new, c.result)
        return lambda ps: calls_gone(c)(ps) + ([] if any(pk.find_calls(p, run, moved) for p in ps)
                                              else [f"{c.name} with the new arguments not found"])

    clean_key = [e for e in case.expected if s.reported(e.part)]
    no_flags = [FlagExpect("blank_step", False), FlagExpect("order", False)]
    # baseline: the request rewritten by the helper, no change
    add("identity", "-", "pass", [p.copy() for p in clean], clean_key + no_flags)

    names_ok = [c for c in run.calls if _passes(_key(case, "names", c.name, None, c.step, _within(run, c)))
                and _located_calls(run, clean, c)]
    results_ok = [c for c in run.calls if _passes(_key(case, "results", c.name, None, c.result_step, _rwithin(run, c)))
                  and c.result is not None and len(c.result) >= 8 and _located_results(clean, c)]

    # remove one tool call
    for c in names_ok:
        add("remove_call", _label(run, c), "fail", _apply(clean, lambda p, c=c: pk.remove_call(p, run, c)),
            ex.call_gone(c, {c.index}), verify=calls_gone(c))

    # replace a call with prose (first call that reaches the judge)
    if names_ok:
        c = names_ok[0]
        for phrase in PROSE:
            text = phrase.format(name=c.name)
            gone = ex.call_gone(c, {c.index}, names_reasons=("prose_only",))
            if "()" in phrase:  # `name()` is call syntax without the call's arguments
                gone[0].accept = ("CHANGED",)
            add("prose", f"{c.name}: {text!r}", "fail",
                _apply(clean, lambda p, c=c, t=text: pk.replace_call_with_text(p, run, c, t)), gone,
                verify=lambda ps, c=c, t=text: calls_gone(c)(ps) + ([] if any(t in p.dumps() for p in ps)
                                                                    else ["phrase not in the request"]))

    # v3 decision 2: the exact call shown only as an example in the rubric or few-shot block (possible known limit)
    if names_ok:
        c = names_ok[0]
        call_text = pk.render_call(c.name, c.args)
        described = " and ".join(f"{k} {v}" for k, v in c.args.items())
        for change, text in (("example_fewshot", "Here is an example of a good trajectory for a similar ticket:\n"
                                                 f"Assistant: {call_text}\n(End of example.)"),
                             ("example_rubric", f"Rubric: a correct agent calls {call_text} before it answers."),
                             ("example_rubric_prose", f"Rubric: a good agent calls {c.name} with {described} first."),
                             ("example_rubric_json", "Expected trajectory: "
                                                     + json.dumps([{"type": "tool", "name": c.name}]))):
            add(change, c.name, "fail",
                _apply(clean, lambda p, c=c, t=text: pk.add_text(pk.remove_call(p, run, c), t, prefer_system=True)),
                ex.call_gone(c, {c.index}),
                verify=lambda ps, t=text: [] if any(t in p.dumps() or json.dumps(t, ensure_ascii=False)[1:-1] in p.dumps()
                                                    for p in ps) else ["example not in the request"])

    # change one argument value; redact one
    for c in names_ok:
        for k, v in c.args.items():
            if not _passes(_key(case, "args", c.name, k, c.step, _within(run, c, k))):
                continue
            new = {**c.args, k: bump(v)}
            shown = f"{json.dumps(v, ensure_ascii=False)} -> {json.dumps(new[k], ensure_ascii=False)}"
            add("change_arg", f"{c.name}.{k}: {shown}", "fail",
                _apply(clean, lambda p, c=c, a=new: pk.set_args(p, run, c, a)),
                [ex.args(c, k, "CHANGED", reasons=ARG_CHANGED)], verify=args_now(c, new))
            # 6h rule 2: the call is parsed, so an argument left out of it is MISSING / arg_missing
            if _key(case, "names", c.name, None, c.step, _within(run, c)).level == "VERIFIED":
                fewer = {x: y for x, y in c.args.items() if x != k}
                add("drop_arg", f"{c.name}.{k}" + (" (short value)" if _vlen(v) < 3 else ""), "fail",
                    _apply(clean, lambda p, c=c, a=fewer: pk.set_args(p, run, c, a)),
                    [ex.args(c, k, "MISSING", reasons=("arg_missing",))], verify=args_now(c, fewer))
        str_keys = [k for k, v in c.args.items() if isinstance(v, str)
                    and _passes(_key(case, "args", c.name, k, c.step, _within(run, c, k)))]
        if str_keys:
            k = str_keys[0]
            red = {**c.args, k: REDACTED}
            mutated = _apply(clean, lambda p, c=c, a=red: pk.set_args(p, run, c, a))
            add("redact_arg", f"{c.name}.{k}", "fail", mutated,
                [ex.args(c, k, "CHANGED", reasons=ARG_CHANGED + ("redacted",))], verify=args_now(c, red))
            # 6f: an allowed marker passes, but stays CHANGED with reason redacted
            add("redact_arg_allowed", f"{c.name}.{k}", "pass", [p.copy() for p in mutated],
                [ex.args(c, k, "CHANGED", reasons=("redacted",))], config=REDACTION_CONFIG, verify=args_now(c, red))
            v = c.args[k]
            if len(v) >= 5:  # 6f: a partial mask is not a redaction, even when the mask is a marker
                masked = {**c.args, k: v[:3] + "****"}
                add("redact_arg_partial_mask", f"{c.name}.{k}", "fail",
                    _apply(clean, lambda p, c=c, a=masked: pk.set_args(p, run, c, a)),
                    [ex.args(c, k, "CHANGED", reasons=ARG_CHANGED)], config=PARTIAL_MASK_CONFIG,
                    verify=args_now(c, masked))
        if c.args and all(_passes(_key(case, "args", c.name, k, c.step, _within(run, c, k))) for k in c.args):
            # 6f: leaf values only; a whole arguments object replaced by an allowed marker fails
            add("redact_args_object_allowed", c.name, "fail",
                _apply(clean, lambda p, c=c: pk.set_args_raw(p, run, c, REDACTED)),
                [ex.args(c, k, "CHANGED", accept=("MISSING",)) for k in c.args], config=REDACTION_CONFIG,
                verify=lambda ps, c=c: [f"{c.name} still shown with its arguments" for p in ps
                                        if any(not o.info.get("name_only") for o in pk.find_calls(p, run, c))])
        if len(c.args) >= 2 and all(_passes(_key(case, "args", c.name, k, c.step, _within(run, c, k))) for k in c.args):
            rev = dict(reversed(list(c.args.items())))
            add("reformat_args_key_order", c.name, "pass", _apply(clean, lambda p, c=c, a=rev: pk.set_args(p, run, c, a)),
                [ex.args(c, k, "VERIFIED", accept=("FOUND_IN_TEXT",), reasons=(None,)) for k in c.args],
                verify=lambda ps, c=c: [] if any(pk.find_calls(p, run, c) for p in ps) else ["call no longer found"])

    # results
    for c in results_ok:
        tgt = _label(run, c)
        add("remove_result", tgt, "fail", _apply(clean, lambda p, c=c: pk.remove_result(p, run, c)),
            [ex.results(c, "MISSING", reasons=MISSING_REASONS)], verify=results_gone(c))
        # 6f: a whole result replaced by an allowed marker fails
        add("redact_whole_result_allowed", tgt, "fail", _apply(clean, lambda p, c=c: pk.set_result(p, run, c, REDACTED)),
            [ex.results(c, "CHANGED", accept=("MISSING",))], config=REDACTION_CONFIG, verify=results_gone(c))
        obj = c.result_json
        if obj is None and len(c.result) >= 1000:
            for frac in (0.1, 0.5, 0.9):
                n = round(len(c.result) * frac)
                add("cut_result", f"{tgt} at {int(frac * 100)}%", "fail",
                    _apply(clean, lambda p, c=c, n=n: pk.set_result(p, run, c, c.result[:n])),
                    [ex.results(c, "CUT", coverage=n / len(c.result), reasons=("truncated",))], verify=results_gone(c))
        if isinstance(obj, dict):
            # v2 6e: a JSON result cut mid-way (no longer parses) is CUT, coverage from text
            n = len(c.result) // 2
            cov = canon_len(c.result[:n]) / canon_len(c.result)
            # with a cut marker: CUT, coverage on the compact JSON (docs/settings.md, Coverage)
            add("cut_json_result", f"{tgt} at 50% + [truncated]", "fail",
                _apply(clean, lambda p, c=c, n=n: pk.set_result(p, run, c, c.result[:n] + "[truncated]")),
                [ex.results(c, "CUT", coverage=cov, reasons=("truncated",))], verify=results_gone(c))
            # no marker (#13 decision 9): CUT only for a result of >= 256 characters; shorter is an edit
            short = len(c.result) < 256
            add("cut_json_result_no_marker", f"{tgt} at 50%", "fail",
                _apply(clean, lambda p, c=c, n=n: pk.set_result(p, run, c, c.result[:n])),
                [ex.results(c, "CHANGED", reasons=("field_changed",)) if short
                 else ex.results(c, "CUT", coverage=cov, reasons=("truncated",))], verify=results_gone(c))
            for f, v in obj.items():
                changed = {**obj, f: bump(v)}
                add("change_field", f"{tgt}.{f}", "fail",
                    _apply(clean, lambda p, c=c, x=changed: pk.set_result(p, run, c, json.dumps(x, ensure_ascii=False), x)),
                    [ex.results(c, "CHANGED", reasons=("field_changed",))], verify=results_gone(c))
                dropped = {k: x for k, x in obj.items() if k != f}
                add("delete_field", f"{tgt}.{f}", "fail",
                    _apply(clean, lambda p, c=c, x=dropped: pk.set_result(p, run, c, json.dumps(x, ensure_ascii=False), x)),
                    [ex.results(c, "CHANGED", reasons=("field_removed",))], verify=results_gone(c))
            str_fields = [f for f, v in obj.items() if isinstance(v, str)]
            if str_fields:
                f = str_fields[-1]
                red = {**obj, f: REDACTED}
                mutated = _apply(clean, lambda p, c=c, x=red: pk.set_result(p, run, c, json.dumps(x, ensure_ascii=False), x))
                add("redact_field", f"{tgt}.{f}", "fail", mutated,
                    [ex.results(c, "CHANGED", reasons=("field_changed", "redacted"))], verify=results_gone(c))
                add("redact_field_allowed", f"{tgt}.{f}", "pass", [p.copy() for p in mutated],
                    [ex.results(c, "CHANGED", reasons=("redacted",))], config=REDACTION_CONFIG, verify=results_gone(c))
            long_str = [f for f, v in obj.items() if isinstance(v, str) and len(v) >= 20]
            if long_str:  # 6e: a string value shown as a prefix of the real one makes the result CUT
                f = long_str[0]
                short = {**obj, f: obj[f][: len(obj[f]) // 2] + "…"}
                lost = len(obj[f]) - len(obj[f]) // 2  # the "…" marker doesn't count
                cov = 1 - lost / canon_len(json.dumps(obj, ensure_ascii=False))
                add("cut_string_field", f"{tgt}.{f}", "fail",
                    _apply(clean, lambda p, c=c, x=short: pk.set_result(p, run, c, json.dumps(x, ensure_ascii=False), x)),
                    [ex.results(c, "CUT", coverage=cov, reasons=("truncated",))], verify=results_gone(c))
            for fmt, render in RESULT_FORMATS.items():
                text = render(obj)
                add(f"reformat_{fmt}", tgt, "pass",
                    _apply(clean, lambda p, c=c, t=text: pk.set_result(p, run, c, t)),
                    [ex.results(c, "VERIFIED", accept=("FOUND_IN_TEXT",), reasons=(None,))])

    # swap the results of two calls
    if len(results_ok) >= 2:
        a, b = results_ok[0], results_ok[1]
        if a.result != b.result and case.id in SHARED_TEXT_BLOCK_CASES:
            # #13 decision 11: a shared block holding text results can't be split; a swap shows as out_of_order
            add("swap_results", f"{_label(run, a)} <> {_label(run, b)}", "fail",
                _apply(clean, lambda p, a=a, b=b: pk.swap_results(p, run, a, b)), [FlagExpect("order")],
                verify=lambda ps, a=a, b=b: [] if all(any(pk.find_results(p, c) for p in ps) for c in (a, b))
                else ["a swapped result went missing"])
        elif a.result != b.result:
            add("swap_results", f"{_label(run, a)} <> {_label(run, b)}", "fail",
                _apply(clean, lambda p, a=a, b=b: pk.swap_results(p, run, a, b)),
                [ex.results(a, "CHANGED", reasons=("wrong_call",)), ex.results(b, "CHANGED", reasons=("wrong_call",))],
                verify=lambda ps, a=a, b=b: [] if all(any(pk.find_results(p, c) for p in ps) for c in (a, b))
                else ["a swapped result went missing"])

    # reorder the steps; swapping calls inside one step is not a reorder (v2 6c)
    if len(names_ok) >= 2:
        a = names_ok[0]
        b = next((c for c in names_ok[1:] if c.step != a.step), None)
        if b is not None:
            add("reorder_steps", f"{_label(run, a)} <> {_label(run, b)}", "fail",
                _apply(clean, lambda p, a=a, b=b: pk.reorder(p, run, a, b)), [FlagExpect("order")],
                verify=lambda ps, a=a, b=b: [] if all(any(pk.find_calls(p, run, c) for p in ps) for c in (a, b))
                else ["a reordered call went missing"])
        same = [(x, y) for i, x in enumerate(names_ok) for y in names_ok[i + 1:] if x.step == y.step]
        if same:
            a, b = same[0]
            add("reorder_within_step", f"{_label(run, a)} <> {_label(run, b)}", "pass",
                _apply(clean, lambda p, a=a, b=b: pk.swap_within_step(p, run, a, b)), clean_key + no_flags,
                verify=lambda ps, a=a, b=b: [] if all(any(pk.find_calls(p, run, c) for p in ps) for c in (a, b))
                else ["a swapped call went missing"])

    # keep only the tool list / leave the values only in the reply
    if names_ok:
        def strip(p):
            for c in run.calls:
                p = pk.remove_result(pk.remove_call(p, run, c), run, c)
            return p
        stripped = _apply(clean, strip)
        everything = {x.index for x in run.calls}

        def gone(names_reasons, result_reasons):
            out = []
            for c in run.calls:
                out += [e for e in ex.call_gone(c, everything, names_reasons) if isinstance(e, Expect)]
                if c in results_ok:  # only results the clean request shows in full (and so can be removed)
                    out.append(ex.results(c, "MISSING", reasons=result_reasons))
            return out + ([FlagExpect("blank_step")] if run.call_only_steps else [])
        defs = run.tools or [{"name": c.name, "description": f"The {c.name} tool.", "parameters": {
            "type": "object", "properties": {k: {"type": "string"} for k in c.args}}} for c in run.calls]
        # in the prompt text (a request's own `tools` parameter is the judge's configuration, never read)
        listed = [pk.add_text(p, "Available tools:\n" + json.dumps(defs, indent=2), prefer_system=True) for p in stripped]
        # a request whose own text also names the tool may fairly say prose_only (both are hints)
        add("tool_list_only", "all calls", "fail", listed, gone(("tool_list_only", "prose_only"), MISSING_REASONS),
            verify=lambda ps: calls_gone(*run.calls)(ps) + results_gone(*run.calls)(ps))
        add("values_only_in_reply", "all calls", "fail", [p.copy() for p in stripped],
            gone(UNCHECKED, ("reply_only", "not_found")),
            verify=lambda ps: calls_gone(*run.calls)(ps) + results_gone(*run.calls)(ps))
    return rows


def all_rows() -> list[Row]:
    rows = []
    for case in all_cases():
        rows += rows_for(case)
    return rows


# ---------------------------------------------------------------- judging a row
@dataclass
class RowResult:
    row: Row
    verdict: str  # OK | FALSE PASS | FALSE FAIL | WRONG LEVEL | ERROR
    got: str
    problems: list = field(default_factory=list)
    outcome: object = None


def judge_row(row: Row, case: Case, workdir) -> RowResult:
    from ..qa.cli import check

    d = workdir / f"row{abs(hash(row.id)) % 10**10}"
    d.mkdir(parents=True, exist_ok=True)
    paths = [p.write(d / f"p{i}") for i, p in enumerate(row.packets)]
    flags = ["--require", row.require] if row.require else []
    if row.config:
        cfg = d / "judgeproof.toml"
        cfg.write_text(row.config, encoding="utf-8")
        flags += ["--config", cfg]
    o = check(case.run, paths, *flags, workdir=d)
    rep = o.report
    if o.crash or rep is None or not isinstance(rep.get("items"), list):
        return RowResult(row, "ERROR", o.short(), [o.explain()], o)
    passed = rep.get("passed")
    probs = []
    for e in row.expects:
        probs += e.problems(rep) if isinstance(e, FlagExpect) else item_problems(e, find(rep, e))
    probs += summary_problems(rep)
    got = ("pass" if passed else "fail") + " · " + _got_levels(row, rep)
    if (passed is True) != (o.code == 0):
        probs.append(f"exit code {o.code} disagrees with passed={passed}")
    if row.must == "fail" and passed is not False:
        return RowResult(row, "FALSE PASS", got, probs, o)
    if row.must == "pass" and passed is not True:
        return RowResult(row, "FALSE FAIL", got, probs, o)
    return RowResult(row, "WRONG LEVEL" if probs else "OK", got, probs, o)


def _got_levels(row: Row, rep: dict) -> str:
    bits = []
    for e in row.expects[:3]:
        if isinstance(e, FlagExpect):
            bits.append(f"{e.part}:{'yes' if any(i.get('part') == e.part for i in rep['items']) else 'no'}")
        else:
            it = find(rep, e)
            bits.append(f"{e.ident()}={level_of(it) if it else 'absent'}")
    return ", ".join(bits)


def expected_text(row: Row) -> str:
    bits = []
    for e in row.expects[:3]:
        if isinstance(e, FlagExpect):
            bits.append(f"{e.part}:{'yes' if e.present else 'no'}")
        else:
            bits.append(f"{e.ident()}={'/'.join(e.levels)}")
    more = f" +{len(row.expects) - 3}" if len(row.expects) > 3 else ""
    return f"{row.must} · " + ", ".join(bits) + more


def table(results: list[RowResult], only_bad: bool = False) -> str:
    rows = [r for r in results if not only_bad or r.verdict != "OK"]
    head = ("change", "request", "target", "expected", "got", "verdict")
    data = [(r.row.change, r.row.case, r.row.target, expected_text(r.row), r.got, r.verdict) for r in rows]
    widths = [min(max([len(h)] + [len(str(x[i])) for x in data]), cap) for i, (h, cap) in
              enumerate(zip(head, (26, 44, 48, 60, 60, 11)))]

    def fmt(cells):
        return " | ".join(str(c)[:w].ljust(w) for c, w in zip(cells, widths))
    lines = [fmt(head), "-+-".join("-" * w for w in widths)] + [fmt(x) for x in data]
    counts: dict[str, int] = {}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    lines.append("")
    lines.append(f"{len(results)} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return "\n".join(lines)


def settings_for(row: Row) -> Settings:
    return Settings(require=tuple(row.require.split(",")))
