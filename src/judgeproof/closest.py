# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Where a user message or final reply that didn't reach the judge as written
differs from what the judge got (0.3.1). It changes only the `detail` text of
an item that is already MISSING / not_found; levels, reasons and exit codes
stay as they are.

- If the whole message is in the request but plain text doesn't count under
  the settings (no `text` extractor), say so, and show no diff.
- Otherwise the longest prefix of the message that the request contains; if
  it is at least ANCHOR characters, show where it stops matching.
- Else the longest suffix, with its own wording.
- Else (or for a message shorter than ANCHOR) the old "not found".

Everything is on the text as compared: whitespace collapsed, one level of
JSON escaping undone, case-folded when case_sensitive is false. The search
looks first in the request's messages with the matching role (the user's
messages for a user item, the last assistant message for the reply), then in
the whole request. The longest match wins, ties go to the first occurrence,
and across packets the longest match wins. Snippets are JSON strings so tests
and scripts can read them back exactly.
"""
from __future__ import annotations

import json

from . import textsearch as ts

ANCHOR = 24    # about four words: a chance match is unlikely, and it survives a change near either end
SHOW = 40      # characters of each side; fits a terminal line and bounds what lands in a CI log
ELLIPSIS = "…"
STRICT = ("not found in a parsed field; it appears only as plain text, which this preset doesn't count")


def longest_suffix(needle: str, haystack: str) -> int:
    """Length of the longest suffix of needle that occurs in haystack."""
    lo, hi = 0, len(needle)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if needle[-mid:] in haystack:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _fold(text: str, case_sensitive: bool) -> str:
    return text if case_sensitive else text.casefold()


def _role_text(packet, part: str, case_sensitive: bool) -> str:
    roles = packet.piece_roles
    if not roles:
        return ""
    if part == "user":
        keep = [t for (t, _), r in zip(packet.pieces, roles) if r and r[0] == "user"]
    else:
        last = None
        for r in roles:
            if r and r[0] in ("assistant", "model"):
                last = r[1]
        keep = [t for (t, _), r in zip(packet.pieces, roles) if last and r and r[1] == last]
    return _fold(ts.normalise("\n".join(keep)), case_sensitive) if keep else ""


def _snippet(text: str, start: int, end: int) -> str:
    start, end = max(0, start), min(len(text), end)
    s = text[start:end]
    return json.dumps((ELLIPSIS if start > 0 else "") + s + (ELLIPSIS if end < len(text) else ""),
                      ensure_ascii=False)


def _best_in(norm: str, hay: str):
    """(kind, length, offset in hay) of the best anchor match, or None."""
    if not hay:
        return None
    d = ts.longest_prefix(norm, hay)
    if ANCHOR <= d < len(norm):
        return ("prefix", d, hay.find(norm[:d]))
    d = longest_suffix(norm, hay)
    if ANCHOR <= d < len(norm):
        return ("suffix", d, hay.find(norm[-d:]))
    return None


def describe(needle: str, part: str, packets, settings, case_sensitive: bool) -> str | None:
    """A better detail for a MISSING user message or reply, or None to keep 'not found'."""
    norm = _fold(ts.normalise(needle), case_sensitive)
    if not norm:
        return None
    if "text" not in settings.extractors and any(norm in _fold(p.full_text, case_sensitive) for p in packets):
        return STRICT
    if len(norm) < ANCHOR:
        return None
    best = None          # (rank, hay, (kind, d, at))
    for p in packets:
        found = None
        for hay in (_role_text(p, part, case_sensitive), _fold(p.full_text, case_sensitive)):
            m = _best_in(norm, hay)
            if m is not None:
                found = (hay, m)
                break
        if found is None:
            continue
        hay, m = found
        rank = m[1]          # across packets the longest match wins; ties go to the first packet
        if best is None or rank > best[0]:
            best = (rank, hay, m)
    if best is None:
        return None
    _, hay, (kind, d, at) = best
    if kind == "prefix":
        run = _snippet(norm, d, d + SHOW)
        judge = _snippet(hay, at + d, at + d + SHOW)
        return f"not found as written; it matches for {d} characters, then differs. run: {run}  judge: {judge}"
    cut = len(norm) - d
    run = _snippet(norm, cut - SHOW, cut)
    judge = _snippet(hay, at - SHOW, at)
    return (f"not found as written; the last {d} characters match; before that it differs. "
            f"run: {run}  judge: {judge}")
