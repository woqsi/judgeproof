# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Judge one #97 row: what the decision expects against what judgeproof did. Used by the tests and the table."""
from __future__ import annotations

import json
import pathlib
import re

from ..qa.cli import Outcome
from .rows import Row
from .verdict import verdict

OK = "OK"
FALSE_PASS = "FALSE PASS"
FALSE_FAIL = "FALSE FAIL"
CHANGED = "VERDICT CHANGED"
WRONG_EXIT = "WRONG EXIT"
NO_WARNING = "NO WARNING"
ERROR = "ERROR"

PROMISE = re.compile(r"\b0\.(?:[4-9]|\d{2,})(?:\.\d+)?\b|\bcoming\b|\bnext (?:release|version)\b|\bplanned\b",
                     re.IGNORECASE)


def _items(o: Outcome, part: str, tool: str, key=None) -> list[dict]:
    r = o.report or {}
    return [it for it in r.get("items", []) if it.get("part") == part and it.get("tool") == tool
            and (key is None or it.get("key") == key)]


def classify(row: Row, o: Outcome, today: dict | None) -> tuple[str, str]:
    """(status, why). `today` is the snapshot verdict for rows that need it."""
    if o.crash:
        return ERROR, "judgeproof raised: " + o.crash.strip().splitlines()[-1]
    out = o.stdout + o.stderr
    if row.expect == "exit2":
        if o.code == 2:
            if o.report is not None:
                return WRONG_EXIT, "exit 2 but a JSON report was written"
            return OK, ""
        if o.code == 0:
            return FALSE_PASS, "exit 0: the unread data was never checked"
        return WRONG_EXIT, f"exit {o.code}, the decision says exit 2"
    if row.expect in ("today", "hosted"):
        if today is None:
            return ERROR, "no snapshot verdict for this row (regenerate today.json)"
        got = verdict(o)
        if got != today:
            return CHANGED, f"today {_short(today)} -> now {_short(got)}"
        if row.expect == "hosted":
            n, name = row.hosted
            if not re.search(rf"\b{n} hosted-tool call", out) or name not in out:
                return NO_WARNING, f"no line saying '{n} hosted-tool call(s) ({name} ...) were not checked'"
            ws = (o.report or {}).get("warnings")
            if not isinstance(ws, list) or not any(name in str(w) for w in ws):
                return NO_WARNING, f"JSON report has no `warnings` entry naming {name}"
        return OK, ""
    if row.expect == "legacy_pass":
        names = _items(o, "names", "issue_refund")
        args = {k: _items(o, "args", "issue_refund", k) for k in ("order_id", "amount")}
        if o.code != 0:
            return FALSE_FAIL, f"exit {o.code}: the judge saw the legacy call, its arguments and its result"
        if not names or not all(it.get("passed") for it in names):
            return CHANGED, "no passing tool-name item for the legacy call: it wasn't read"
        if not all(v and all(it.get("passed") for it in v) for v in args.values()):
            return CHANGED, "the legacy call's arguments are not passing items"
        return OK, ""
    if row.expect == "legacy_fail":
        names = _items(o, "names", "issue_refund")
        if o.code == 0:
            return FALSE_PASS, "exit 0: the judge never saw the legacy call"
        if o.code != 1:
            return WRONG_EXIT, f"exit {o.code}, the decision says the call is read and checked (exit 1)"
        if not names or any(it.get("passed") for it in names):
            return CHANGED, "exit 1, but not because of the legacy call's tool-name item"
        return OK, ""
    if row.expect == "exit1":
        if o.code == 0:
            return FALSE_PASS, "exit 0: the judge didn't see the call as it was"
        if o.code != 1:
            return WRONG_EXIT, f"exit {o.code}, expected exit 1 (the call is read and fails)"
        return OK, ""
    if row.expect == "never_pass":
        if o.code == 0:
            return FALSE_PASS, "exit 0 on a call the judge never saw"
        return OK, ""
    return ERROR, f"unknown expectation {row.expect}"


def message_problems(row: Row, o: Outcome, run_path: pathlib.Path) -> list[str]:
    """Error-text rules from the decision (Product's messages). Only for exit-2 rows."""
    err = o.stderr
    probs = []
    if "error:" not in err:
        probs.append("no 'error:' line on stderr")
    if run_path.name not in err:
        probs.append(f"the run file ({run_path.name}) isn't named")
    if "Chat Completions" not in err or "Anthropic Messages" not in err:
        probs.append("doesn't say what this version reads (Chat Completions and Anthropic Messages)")
    import judgeproof
    m = PROMISE.search(err.replace(judgeproof.__version__, "<this version>"))
    if m:
        probs.append(f"promises a version or a future: {m.group(0)!r}")
    if row.no_events and "no user message" not in err:
        probs.append("rule (a) message missing ('no user message, tool call, tool result or reply was found')")
    if row.marker and row.marker not in err:
        probs.append(f"the marker {row.marker!r} isn't named")
    if row.fmt and row.fmt not in err:
        probs.append(f"the format {row.fmt!r} isn't named")
    if row.index is not None and not re.search(rf"\[{row.index}\]", err):
        probs.append(f"entry [{row.index}] isn't named")
    if row.offending is not None and row.index is not None:
        named = {int(i) for i in re.findall(r"\[(\d+)\]", err)}
        inserted = set(range(row.index, row.index + row.offending))
        if len(named & inserted) > 5:
            probs.append(f"names {len(named & inserted)} entries; at most 5")
        more = re.search(r"and (\d+) more", err)
        if row.offending > 5 and (not more or int(more.group(1)) != row.offending - 5):
            probs.append(f"no 'and {row.offending - 5} more'")
        if row.offending <= 5 and more:
            probs.append(f"says '{more.group(0)}' with only {row.offending} entries")
    if row.pure:
        if "looks like" not in err:
            probs.append("a file entirely in another format should read 'looks like ...'")
        if "mix" in err.lower():
            probs.append("calls a single-format file 'mixed'")
    own = {"openai_chat": "OpenAI Chat Completions", "anthropic_messages": "Anthropic Messages"}
    head = re.search(r"looks like (.+?), which can't be read as (\w+)", err)
    if head and own.get(head.group(2), "\0") in head.group(1):
        probs.append(f"says the file looks like the format it was read as: {head.group(0)!r}")
    return probs


def schema_problems(o: Outcome) -> list[str]:
    """The written report must validate against the shipped schema (a new `warnings` field included)."""
    if not isinstance(o.report, dict):
        return []
    import jsonschema

    import judgeproof  # the package under test, wherever it was imported from (not this checkout's src)
    schema_path = pathlib.Path(judgeproof.__file__).with_name("report.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.validators.validator_for(schema)(schema)
    errs = sorted(validator.iter_errors(o.report), key=lambda e: list(e.path))
    return [f"{'/'.join(map(str, e.path)) or '(top)'}: {e.message[:160]}" for e in errs[:5]]


def _short(v: dict) -> str:
    if v is None:
        return "none"
    s = f"exit {v.get('exit')}"
    if "passed" in v:
        sm = v.get("summary") or {}
        s += f", passed={v['passed']}, {sm.get('passed')}/{sm.get('total')} items"
    return s
