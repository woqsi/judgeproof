# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The event model shared by both sides of `input check`.

An agent run (what happened) and a judge request (what the judge was shown)
are both turned into the same kinds of events: tool calls and tool results,
plus the user's messages and the final reply on the run side. The checks
then compare events with events instead of searching flat text.

This module also holds value comparison: `45` equals `"45"`, key order and
whitespace don't matter, numbers may differ by `number_tolerance`.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

LEVELS = ("VERIFIED", "FOUND_IN_TEXT", "CHANGED", "CUT", "MISSING")
EXTRACTORS = ("native", "json", "call_syntax", "labelled", "text")
PARTS = ("user", "names", "args", "results", "reply")

# Which extractor wins when two of them found the same thing.
EXTRACTOR_RANK = {name: i for i, name in enumerate(EXTRACTORS)}


@dataclass
class Message:
    """A user message or the final reply of the run."""
    role: str
    text: str
    step: int


@dataclass
class Call:
    """A tool call. On the run side `step` is the message index; on the judge
    side `extractor`, `path` and `pos` say where it was found. `args` is None
    when the judge was shown the call's name but not its arguments."""
    name: str
    args: Any = None
    step: int | None = None
    call_id: str | None = None
    extractor: str | None = None
    path: str | None = None
    pos: tuple = ()
    span: tuple | None = None   # (piece index, start, end) in the packet's text
    positional: bool = False     # call syntax with positional arguments


@dataclass
class Result:
    """A tool result. `text` is the result as text; `value` is the parsed
    JSON (dict or list) when there is one, else None.

    Run side: `call` is the call it answers. Judge side: `link_calls` are
    judge calls it is shown with (by id, by position, or the object it sits
    in), `link_names` are tool names written next to it (`Tool (name):`)."""
    text: str
    value: Any = None
    step: int | None = None
    call_id: str | None = None
    name: str | None = None
    call: Call | None = None
    extractor: str | None = None
    path: str | None = None
    pos: tuple = ()
    link_calls: list = field(default_factory=list)
    link_names: list = field(default_factory=list)
    anonymous: bool = False     # a JSON value with no label or structure around it
    has_json: bool = False      # a block's text whose JSON values are also candidates of their own
    block: tuple | None = None  # the labelled block it came from (piece, start)
    reusable: bool = False      # a block that holds several results at once


@dataclass
class Run:
    format: str
    users: list[Message]
    calls: list[Call]
    results: list[Result]
    reply: Message | None
    # assistant steps that hold only tool calls: (step, [index into calls])
    call_only_steps: list[tuple[int, list[int]]]
    # what the reader read but didn't check, said in words (hosted-tool calls)
    warnings: list[str] = field(default_factory=list)


# ---------- values ----------

def parse_json_value(text: Any):
    """A dict or list parsed from text, or None."""
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s or s[0] not in "{[":
        return None
    try:
        value = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, (dict, list)) else None


def parse_args(raw: Any) -> dict:
    """Tool-call arguments as a dict. A JSON string is decoded; anything that
    isn't an object is kept under the key 'arguments'."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return {"arguments": raw}
    if isinstance(raw, dict):
        return raw
    return {"arguments": raw}


def content_text(content: Any) -> str:
    """Text of a message or result content: a string, or a list of blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    out.append(block["text"])
                elif "content" in block:
                    out.append(content_text(block["content"]))
        return "\n".join(out)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


_WS = re.compile(r"\s+")
# A numeral written the canonical way: no leading zeros, no "+", no exponent.
# Only these strings are read as numbers, so "00123" (an id, a ZIP code) never equals 123.
_CANONICAL_NUMERAL = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?")
# What tools append when they cut a long value.
_CUT_MARKERS = re.compile(r"\s*(?:\.\.\.|…|\[\s*(?:truncated|cut|\.\.\.)[^\]]*\]|\(\s*(?:truncated|cut)[^)]*\))\s*$",
                          re.IGNORECASE)


_MARKER_START = re.compile(r"\s*(?:\.\.\.|…|\[\s*(?:truncated|cut|\.\.\.)[^\]]*\]|\(\s*(?:truncated|cut)[^)]*\))",
                           re.IGNORECASE)
# A prefix with no cut marker counts as a cut only for a long value that lost
# a real part of itself (contract v3, decision 9); a shorter or nearly whole
# value shown as a prefix is a change: "1Z999AA1012345678" for "...784".
CUT_MIN_LENGTH = 256
CUT_MIN_HIDDEN = 16


def starts_with_marker(text: str) -> bool:
    """The text begins with a cut marker such as "..." or "[truncated]"."""
    return bool(_MARKER_START.match(text))


def bare_cut_allowed(full_length: int, hidden: int) -> bool:
    """Without a marker, a prefix is a cut only for a long value that lost at least CUT_MIN_HIDDEN characters."""
    return full_length >= CUT_MIN_LENGTH and hidden >= CUT_MIN_HIDDEN


def without_cut_marker(text: str) -> str:
    """A cut string without the "..." or "[truncated]" a tool appended."""
    return _CUT_MARKERS.sub("", text)


def norm_text(s: str, case_sensitive: bool = True) -> str:
    s = _WS.sub(" ", unicodedata.normalize("NFC", s)).strip()
    return s if case_sensitive else s.casefold()


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def written_length(value: Any) -> int:
    """Length of a scalar as written in the run's JSON: "en" is 2, true is 4,
    1.0 is 3 (the quotes of a string don't count)."""
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, ensure_ascii=False))


def show(v: Any, limit: int = 60) -> str:
    """A value for a message: short, JSON-like."""
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= limit else s[: limit - 3] + "..."


@dataclass
class Compare:
    number_tolerance: float = 0.0
    case_sensitive: bool = True
    ignore_fields: tuple = ()
    redaction_markers: tuple = ()

    def ignored(self, path: str) -> bool:
        """Field and argument names match at any depth (names only, not paths)."""
        if not self.ignore_fields or not path:
            return False
        last = re.sub(r"\[\d+\]$", "", path)
        last = re.split(r"\.", last)[-1]
        return last in self.ignore_fields

    def redacted(self, judge_value: Any) -> bool:
        """A whole leaf value replaced by one of the configured markers.
        Partial masks (HP-****) don't count."""
        return isinstance(judge_value, str) and judge_value.strip() in self.redaction_markers

    def scalars_equal(self, a: Any, b: Any) -> bool:
        """45 = "45" = 45.0 and true = "true". Two strings compare as strings,
        so "00123" never equals 123. number_tolerance applies to JSON numbers
        only; float rounding noise (1e-9 relative) only when one side is a float."""
        if isinstance(a, (dict, list, tuple)) or isinstance(b, (dict, list, tuple)):
            return False
        if a is None or b is None:
            other = b if a is None else a
            return other is None or (isinstance(other, str) and other.strip().lower() in ("null", "none"))
        if isinstance(a, bool) or isinstance(b, bool):
            if isinstance(a, bool) and isinstance(b, bool):
                return a == b
            text, flag = (b, a) if isinstance(a, bool) else (a, b)
            return isinstance(text, str) and text.strip().lower() == ("true" if flag else "false")
        if _is_number(a) and _is_number(b):
            if isinstance(a, int) and isinstance(b, int):
                return abs(a - b) <= self.number_tolerance
            return abs(a - b) <= self.number_tolerance + 1e-9 * max(1.0, abs(a), abs(b))
        if _is_number(a) or _is_number(b):
            num, text = (a, b) if _is_number(a) else (b, a)
            if not isinstance(text, str) or not _CANONICAL_NUMERAL.fullmatch(text.strip()):
                return False
            other = float(text.strip())
            if isinstance(num, int) and "." not in text:
                return num == int(text.strip())
            return abs(num - other) <= 1e-9 * max(1.0, abs(num), abs(other))
        return norm_text(str(a), self.case_sensitive) == norm_text(str(b), self.case_sensitive)

    def is_cut(self, run: Any, judge: Any) -> bool:
        """The judge's string is the start of the run's string, with a cut
        marker ("...", "[truncated]"), or without one when the value is long
        and lost a real part (decision 9)."""
        if not isinstance(run, str) or not isinstance(judge, str):
            return False
        bare = _CUT_MARKERS.sub("", judge)
        shown = norm_text(bare, self.case_sensitive)
        full = norm_text(run, self.case_sensitive)
        if not (0 < len(shown) < len(full) and full.startswith(shown)):
            return False
        return bare != judge or bare_cut_allowed(len(run), len(full) - len(shown))

    def cut_has_marker(self, judge: Any) -> bool:
        return isinstance(judge, str) and _CUT_MARKERS.sub("", judge) != judge

    def diff(self, run: Any, judge: Any, path: str = "") -> list[tuple[str, str, Any, Any]]:
        """Differences between a run value and what the judge was shown, as
        (path, kind, run value, judge value). Kind is 'changed', 'missing',
        'cut' (a string shown only in part) or 'redacted' (a leaf replaced by
        a configured marker). Empty when they match."""
        if isinstance(run, dict):
            judge_obj = parse_json_value(judge) if isinstance(judge, str) else judge
            if not isinstance(judge_obj, dict):
                return [(path, "changed", run, judge)]
            out = []
            for key, value in run.items():
                sub = f"{path}.{key}" if path else str(key)
                if self.ignored(sub):
                    continue
                if key not in judge_obj:
                    out.append((sub, "missing", value, None))
                else:
                    out.extend(self.diff(value, judge_obj[key], sub))
            return out
        if isinstance(run, (list, tuple)):
            judge_list = parse_json_value(judge) if isinstance(judge, str) else judge
            if isinstance(judge_list, tuple):
                judge_list = list(judge_list)
            if not isinstance(judge_list, list):
                return [(path, "changed", run, judge)]
            out = []
            for i, value in enumerate(run):
                sub = f"{path}[{i}]"
                if i >= len(judge_list):
                    out.append((sub, "missing", value, None))
                else:
                    out.extend(self.diff(value, judge_list[i], sub))
            return out
        if self.scalars_equal(run, judge):
            return []
        if self.redacted(judge):
            return [(path, "redacted", run, judge)]
        if self.is_cut(run, judge):
            return [(path, "cut", run, judge)]
        return [(path, "changed", run, judge)]


def real_diffs(diffs) -> list:
    """Differences that aren't an allowed redaction."""
    return [d for d in diffs if d[1] != "redacted"]


def leaves(value: Any, path: str = ""):
    """(path, key, scalar) for every scalar leaf; key is None for list items."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves_keyed(v, f"{path}.{k}" if path else str(k), str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _leaves_keyed(v, f"{path}[{i}]", None)
    else:
        yield path, None, value


def _leaves_keyed(value, path, key):
    if isinstance(value, (dict, list, tuple)):
        yield from leaves(value, path)
    else:
        yield path, key, value


def leaf_weight(v: Any) -> int:
    return max(1, len(str(v))) if v is not None else 1
