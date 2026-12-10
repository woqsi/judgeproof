# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Layer e: the text-search fallback (the 0.1.2 engine).

It runs only on judge text that no parser could read, and what it finds is
reported as FOUND_IN_TEXT, never VERIFIED. The rules are the ones 0.1.1 and
0.1.2 added after false passes: a value counts only next to its own key, a
tool name only where it is shown as a call.
"""
from __future__ import annotations

import bisect
import functools
import json
import re

from .events import bare_cut_allowed, leaves, starts_with_marker

# What renderers put between a key and its value: JSON, Python repr, YAML,
# key=value, Markdown tables, XML tags.
_KEY_VALUE_GAP = r"[\s\"'`:=|,<>/\[\]{}()\-]{1,12}"


@functools.lru_cache(maxsize=4096)
def normalise(text: str) -> str:
    """Undo one level of JSON escaping and collapse whitespace, so formatting
    differences (indentation, embedded json.dumps output) don't hide content."""
    text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t").replace("\\\\", "\\")
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    return re.sub(r"\s+", " ", text).strip()


def bounded(text: str) -> str:
    """Regex for text that does not start or end inside a longer word or number."""
    pattern = re.escape(text)
    if re.match(r"\w", text):
        pattern = r"(?<!\w)" + pattern
    if re.search(r"\w$", text):
        pattern += r"(?!\w)"
    return pattern


COPY_MIN_EXTENSION = 20
# A message shorter than this ("4411", "Done.") is a whole line in too many
# places to treat every exact match of it as a copy (the floor of decision 10).
COPY_MIN_WHOLE = 20


class Quotes:
    """Copies of the user's message and the agent's reply inside the judge's
    text. Neither is the trajectory, so a find inside a copy of them doesn't
    count as a tool call, argument or result (the 0.1.1 reply leak, and the
    order id typed by the user).

    A value is inside a copy, wherever it is, when the letters and digits
    around the value go on matching the same message (punctuation and
    spacing aside) for at least COPY_MIN_EXTENSION more characters, or up to
    the message's start or end, or when the value is the whole message as
    written and the message is at least COPY_MIN_WHOLE characters. The
    characters are counted around the value itself, so a key next to it
    ("order_id: ") counts toward the copy.
    A few shared characters next to a value ("4411" before "status") don't
    make a copy. Known limit: an agent that pastes its tool output into its
    reply, with the judge shown that output as plain text, has the output
    taken for a copy (a false fail; a parsed block is unaffected)."""

    def __init__(self, messages, full_text: str = ""):
        self.messages = []
        for m in messages:
            norm = normalise(m)
            skel = _skeleton(norm)[0]
            if skel:
                self.messages.append((norm, skel))
        self._cache: tuple = ("", "", [])

    def _hay(self, hay: str):
        if self._cache[0] is not hay:
            skel, where = _skeleton(hay)
            self._cache = (hay, skel, where)
        return self._cache[1], self._cache[2]

    def covers(self, hay: str, a: int, b: int) -> bool:
        hs, where = self._hay(hay)
        sa, sb = bisect.bisect_left(where, a), bisect.bisect_left(where, b)
        span = hs[sa:sb]
        if not span:
            return False
        for norm, text in self.messages:
            t = text.find(span)
            while t >= 0:
                left = 0
                while sa - left > 0 and t - left > 0 and hs[sa - left - 1] == text[t - left - 1]:
                    left += 1
                right = 0
                while sb + right < len(hs) and t + len(span) + right < len(text) and \
                        hs[sb + right] == text[t + len(span) + right]:
                    right += 1
                reaches_end = (left or right) and (t - left == 0 or t + len(span) + right == len(text))
                if left + right >= COPY_MIN_EXTENSION or reaches_end:
                    return True
                if left + right == 0 and len(span) == len(text) and len(norm) >= COPY_MIN_WHOLE:
                    # the find is the whole message: a copy only where the message stands as written
                    at = _whole_copy(norm, hay, max(0, a - len(norm)))
                    while at is not None and at <= b:
                        if at <= a and b <= at + len(norm):
                            return True
                        at = _whole_copy(norm, hay, at + 1)
                t = text.find(span, t + 1)
        return False


def _whole_copy(norm: str, hay: str, start: int) -> int | None:
    """Where the whole message appears verbatim (spacing aside) as text of its
    own, not inside a longer word, from `start`; None if nowhere."""
    at = hay.find(norm, start)
    while at >= 0:
        before = hay[at - 1] if at else " "
        after = hay[at + len(norm)] if at + len(norm) < len(hay) else " "
        if not (before.isalnum() and norm[:1].isalnum()) and not (after.isalnum() and norm[-1:].isalnum()):
            return at
        at = hay.find(norm, at + 1)
    return None


def _skeleton(text: str) -> tuple[str, list]:
    """The letters and digits of a text, and where each one sits in it."""
    where = [i for i, ch in enumerate(text) if ch.isalnum()]
    return "".join(text[i] for i in where), where


def present(sub: str, haystack: str, quotes: Quotes | None = None) -> bool:
    """`sub` occurs in the haystack outside copies of the user message and reply."""
    at = haystack.find(sub)
    while at >= 0:
        if quotes is None or not quotes.covers(haystack, at, at + len(sub)):
            return True
        at = haystack.find(sub, at + 1)
    return False


def found(key, value: str, haystack: str, quotes: Quotes | None = None, lo: int = 0, hi: int | None = None) -> bool:
    """A value in the haystack (between lo and hi), next to its own key when it
    has one, and not inside a copy of the user message or reply."""
    hi = len(haystack) if hi is None else hi
    if key is None:
        at = haystack.find(value, lo, hi)
        while at >= 0:
            if quotes is None or not quotes.covers(haystack, at, at + len(value)):
                return True
            at = haystack.find(value, at + 1, hi)
        return False
    pattern = re.compile(bounded(normalise(str(key))) + _KEY_VALUE_GAP + "(" + bounded(value) + ")")
    return any(quotes is None or not quotes.covers(haystack, m.start(1), m.end(1))
               for m in pattern.finditer(haystack, lo, hi))


def keyed_units(value, min_len: int) -> list[tuple]:
    """(key, normalised text) for every scalar leaf worth searching: keyed
    leaves always, lone leaves (list items) only from text_min_value_length chars."""
    units = []
    for _, key, leaf in leaves(value):
        if leaf is None or isinstance(leaf, bool):
            continue
        text = normalise(str(leaf))
        if text and (key is not None or len(text) >= min_len):
            units.append((key, text))
    return units


def arg_pairs(args: dict | None, min_len: int) -> list[tuple]:
    """(key, value) pairs of a call's arguments that the name check may use
    as evidence: values shorter than text_min_value_length are too common to count."""
    if not args:
        return []
    return [(k, v) for k, v in keyed_units(args, min_len) if len(v) >= min_len]


# Words that mark a key holding a tool name: "name", "tool", "function",
# "tool_name", "gen_ai.tool.name", "action" and the like.
_CALL_KEY = r"(?<![\w.])[\w.\-]*(?:name|tool|function|action)[\w.\-]*"


def _structured_name_patterns(named: str) -> list:
    """Patterns where a tool name is the value of a name/tool/function key in
    structured text. Plain prose ("the tool lookup_order", "Function:
    lookup_order should be called") is deliberately not matched."""
    k = _CALL_KEY
    q = r"[\"'`]"
    return [
        q + k + q + r"\s*[:=]\s*" + q + r"?" + named,         # "name": "x", 'tool': 'x'
        k + r"\s*[:=]\s*" + q + named + q,                     # name: "x", tool='x'
        k + r"\s*=\s*" + named,                                # name=x
        r"\|\s*" + k + r"\s*\|\s*`?" + named + r"`?\s*\|",     # | tool | x |
        r"<" + k + r"(?:\s[^>]*)?>\s*" + named + r"\s*<",       # <tool>x</tool>, <name>x</name>; not prose in a tag
    ]


_CALL_WINDOW = 400
# A tool *definition* (a list of available tools) puts the name next to a
# parameter schema; a tool *call* does not. Definitions don't count as calls.
_SCHEMA_NEAR = re.compile(r"(?<![\w.])(?:parameters|properties|input_schema|inputSchema)(?![\w.])")
_SCHEMA_WINDOW = 300


def call_seen(name: str, args: list, haystack: str, quotes: Quotes | None = None) -> bool:
    """True if the text shows this call. Any of:
    - the name as the value of a name/tool/function key in structured text
      (JSON, Python repr, key=value, a table cell, an XML tag), not followed by
      a parameter schema (that would be a list of available tools);
    - name( followed by one of the call's arguments next to its own key, or
      name( alone if the call has no arguments;
    - the name within a few hundred characters of one of its arguments next to
      its own key ("called lookup_order with order_id 4411").
    A tool name in plain prose ("the agent should use the tool lookup_order",
    "Function: lookup_order should be called first") does not count."""
    nm = normalise(name)
    if not nm:
        return True
    named = bounded(nm)

    def own(m) -> bool:   # not inside a copy of the user message or reply
        return quotes is None or not quotes.covers(haystack, m.start(), m.end())
    for pattern in _structured_name_patterns(named):
        for m in re.finditer("(?i)" + pattern, haystack):
            if own(m) and not _SCHEMA_NEAR.search(haystack, m.end(), m.end() + _SCHEMA_WINDOW):
                return True
    for m in re.finditer(named + r"\s*\(", haystack):
        if not own(m):
            continue
        if not args:
            return True
        if any(found(k, v, haystack, quotes, m.end(), m.end() + _CALL_WINDOW) for k, v in args):
            return True
    if args:
        for m in re.finditer(named, haystack):
            if own(m) and any(found(k, v, haystack, quotes, max(0, m.start() - _CALL_WINDOW), m.end() + _CALL_WINDOW)
                              for k, v in args):
                return True
    return False


def longest_prefix(needle: str, haystack: str) -> int:
    """Length of the longest prefix of needle that occurs in haystack."""
    lo, hi = 0, len(needle)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if needle[:mid] in haystack:
            lo = mid
        else:
            hi = mid - 1
    return lo


def raw_share(raw: str, norm_len: int) -> float:
    """Share of `raw` covered by the first `norm_len` characters of its
    whitespace-collapsed form, so a cut is reported in the run's own
    characters (a result cut at half its length shows 50%)."""
    if not raw:
        return 1.0
    count, emitted_space, started = 0, False, False
    for i, ch in enumerate(raw):
        if count >= norm_len and not ch.isspace():   # whitespace right after the cut counts as shown
            return i / len(raw)
        if ch.isspace():
            if started and not emitted_space:
                count += 1
                emitted_space = True
        else:
            count += 1
            started = True
            emitted_space = False
    return 1.0


@functools.lru_cache(maxsize=64)
def marker_after(needle: str, haystack: str, lcp: int) -> bool:
    """A cut marker ("...", "[truncated]") right after the shown prefix of needle."""
    at = haystack.find(needle[:lcp]) if lcp else -1
    return at >= 0 and starts_with_marker(haystack[at + lcp: at + lcp + 40])


def continues_after(needle: str, haystack: str, lcp: int) -> bool:
    """After the longest shown prefix of `needle`, does the haystack go on
    with the rest of it (after a few different characters)? Then the text
    was changed there, not cut: "$10 store credit" shown as "$50 store credit"."""
    at = haystack.find(needle[:lcp])
    if at < 0:
        return False
    tail = haystack[at + lcp: at + lcp + 400]
    rest = needle[lcp:]
    for skip in range(0, 33):
        probe = rest[skip: skip + 20]
        if len(probe) < 20:
            break
        if probe in tail:
            return True
    return False


def canonical_json(text: str) -> str:
    """Text with whitespace outside quoted strings removed, so a JSON value
    and a cut-off copy of it compare character by character whatever the
    indentation."""
    out, quote, escape = [], None, False
    for ch in text:
        if quote:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            out.append(ch)
        elif not ch.isspace():
            out.append(ch)
    return "".join(out)


def result_in_text(run_text: str, run_value, haystack: str, min_len: int,
                   quotes: Quotes | None = None) -> tuple[str, float, str]:
    """Look for a tool result in text. Returns (outcome, coverage, detail),
    outcome 'all', 'cut', 'changed' (its start is there, but too little is
    hidden to call it a cut) or 'none'.

    A JSON value counts only where each value sits next to its own key, so a
    value the judge saw elsewhere (the user message, the reply) doesn't count.
    A result counts as cut when what is there is its beginning."""
    norm = normalise(run_text)
    if not norm:
        return "all", 1.0, "empty result"
    if present(norm, haystack, quotes):
        return "all", 1.0, "all of it"
    if run_value is not None:
        units = keyed_units(run_value, min_len)
        if not units:
            return "none", 0.0, "nothing to search for"
        hits = [found(k, v, haystack, quotes) for k, v in units]
        if quotes is not None and any(not h and found(k, v, haystack) for (k, v), h in zip(units, hits)):
            # some of its values are there only inside a copy of the reply or the user's message:
            # that copy explains the rest too, so the result itself isn't shown
            return "none", 0.0, "its values appear only inside a copy of the reply or the user's message"
        total = sum(len(v) for _, v in units)
        share = sum(len(v) for (_, v), h in zip(units, hits) if h) / total
        if all(hits):
            return "all", 1.0, "every value next to its key"
        canon = canonical_json(json.dumps(run_value, ensure_ascii=False))
        lcp = longest_prefix(canon, canonical_json(haystack))
        prefix_share = lcp / len(canon) if canon else 0.0
        first_miss = hits.index(False)
        lost = ", ".join(str(k) for (k, _), h in zip(units, hits) if not h and k is not None)
        # coverage of a cut JSON result: the share of its canonical text shown,
        # or the share of its values when it was reformatted before the cut
        cov = prefix_share if lcp >= 16 else share
        canon_hay = canonical_json(haystack)
        cut_ok = marker_after(canon, canon_hay, lcp) or bare_cut_allowed(len(run_text), round((1 - cov) * len(canon)))
        prefix = first_miss > 0 and not any(hits[first_miss:])
        start_only = not any(hits) and lcp >= 16 and not continues_after(canon, canon_hay, lcp)
        if (prefix or start_only) and not cut_ok:
            # the start is shown, but without a marker and too little of a short value is
            # hidden to call it a cut (decision 9): a change
            return "changed", cov, f"shown only up to {first_miss} of {len(units)} values, with no cut marker; " \
                                   f"missing: {lost}"
        if prefix:
            return "cut", cov, f"cut after {first_miss} of {len(units)} values; lost fields: {lost}"
        if start_only:
            return "cut", prefix_share, f"cut after {lcp} of {len(canon)} characters; lost fields: {lost}"
        return "none", share, f"{share:.0%} of its values appear, not as this result"
    lines = [normalise(line) for line in run_text.splitlines()]
    lines = [line for line in lines if len(line) >= max(1, min_len)]
    lcp = longest_prefix(norm, haystack)
    if not lines:
        return "none", 0.0, "not found"
    hits = [present(line, haystack, quotes) for line in lines]
    if quotes is not None and any(not h and line in haystack for line, h in zip(lines, hits)):
        return "none", 0.0, "its lines appear only inside a copy of the reply or the user's message"
    total = sum(len(line) for line in lines)
    share = sum(len(line) for line, h in zip(lines, hits) if h) / total
    if all(hits):
        return "all", 1.0, "every line"
    first_miss = hits.index(False)
    cut_ok = marker_after(norm, haystack, lcp) or bare_cut_allowed(len(run_text), len(norm) - lcp)
    if lcp >= 16 and not any(hits[first_miss + 1:]) and not continues_after(norm, haystack, lcp) and not cut_ok:
        return "changed", max(raw_share(run_text, lcp), share), "its end differs, with no cut marker"
    if cut_ok and lcp >= 16 and not any(hits[first_miss + 1:]) and not continues_after(norm, haystack, lcp):
        cov = max(raw_share(run_text, lcp), share)
        return "cut", cov, f"cut after {lcp:,} of {len(norm):,} characters"
    return "none", share, f"{share:.0%} of its lines appear, not in order from the start"
