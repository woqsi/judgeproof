# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The canary check (experimental): tell the agent's trajectory from the
eval's own text (rubric, few-shot examples, reference answers).

Given a canary run (`judgeproof input canary`) and one or more judge requests
captured from it, four checks run: the real run against the real requests
(the normal check), the canary run against the canary requests, the real run
against the canary requests, and the canary run against the real requests.

An item (a call, a result, the user message, the reply) counts only if:
1. the trajectory renders it: the canary's version is found in a canary
   request;
2. a real request has more finds of it, of some kind (a parsed call or
   block, a text find, an occurrence of the message), than any canary
   request has **template copies** of it: finds of the *real* values in a
   request that never had them, not counting the canary item's own position
   (a value the canary can't change, like "" or a one-member enum, is found
   at the same place in both).
A call is decided as a whole, and its arguments follow it. A call shown by
name only can't be told from the template (the canary keeps tool names).
Otherwise the item is MISSING with reason `template_only`.
"""
from __future__ import annotations

import re
from collections import Counter

from . import textsearch as ts
from .events import leaves
from .match import Item

FOUND = ("VERIFIED", "FOUND_IN_TEXT", "CUT")
_DECIDED = ("user", "reply", "names", "results")


def _keyed(items: list[Item]) -> dict:
    seen: dict = {}
    out = {}
    for it in items:
        if it.part not in _DECIDED + ("args",):
            continue
        base = (it.part, it.step, it.tool, it.key)
        n = seen.get(base, 0)
        seen[base] = n + 1
        out[id(it)] = base + (n,)
    return out


def _index(items: list[Item]) -> dict:
    keys = _keyed(items)
    return {keys[id(it)]: it for it in items if id(it) in keys}


def _per_request(copies) -> Counter:
    """Finds per kind in the request that shows most of them: several captures of the same eval
    (retries, sampling) each show the template once, so copies aren't summed across requests."""
    per: dict = {}
    for kind, ident, _ in copies:
        per.setdefault(ident[0], Counter())[kind] += 1
    out = Counter()
    for counts in per.values():
        for kind, n in counts.items():
            out[kind] = max(out[kind], n)
    return out


def _same_value(part, k, run, canary_run) -> bool:
    """The canary couldn't change this item (booleans aside, all values equal)."""
    if part == "names" and k < len(run.calls):
        return run.calls[k].args == canary_run.calls[k].args
    if part == "results" and k < len(run.results):
        return run.results[k].text == canary_run.results[k].text
    return False


def _canary_values(part, k, run, canary_run, msg_text=None) -> list[str]:
    """The canary values of an item that differ from the real ones, as text to search for."""
    if part == "names" and k < len(run.calls):
        real = {p: v for p, _, v in leaves(run.calls[k].args or {})}
        return [ts.normalise(str(v)) for p, _, v in leaves(canary_run.calls[k].args or {})
                if v is not None and not isinstance(v, bool) and real.get(p) != v and len(str(v)) >= 3]
    if part == "results" and k < len(run.results):
        c = canary_run.results[k]
        if c.value is not None:
            real = {p: v for p, _, v in leaves(run.results[k].value)}
            return [ts.normalise(str(v)) for p, _, v in leaves(c.value)
                    if v is not None and not isinstance(v, bool) and real.get(p) != v and len(str(v)) >= 3]
        return [x for x in (ts.normalise(line) for line in c.text.splitlines()) if len(x) >= 3][:5]
    if msg_text:
        return [ts.normalise(msg_text)]
    return []


def apply_canary(run, canary_run, items, canary_items, cross_items, real_text: str) -> dict:
    """Demote items found only in the eval's template. Returns summary.template."""
    keys = _keyed(items)
    canary, cross = _index(canary_items), _index(cross_items)
    users = {m.step: (m, c) for m, c in zip(run.users, canary_run.users)}
    names = [it for it in items if it.part == "names"]
    results = [it for it in items if it.part == "results"]
    stats = Counter()

    def demote(it: Item, where: dict | None, detail: str):
        # template_only only with a template copy to point at; otherwise the canary request simply
        # doesn't show the item, which is not_found
        reason = "template_only" if where is not None else "not_found"
        stats[reason] += 1
        it.level, it.reason, it.detail = "MISSING", reason, detail
        it.template_found_in = where
        it.found_in = None
        if it.part == "results":
            it.coverage = 0.0
        it.passed = not it.required

    for it in items:
        # CUT too: a cut copy that only the template shows (an "example observation") isn't the result
        if it.part not in _DECIDED or it.level not in ("VERIFIED", "FOUND_IN_TEXT", "CUT"):
            continue
        key = keys.get(id(it))
        c, x = canary.get(key), cross.get(key)
        k = names.index(it) if it.part == "names" else results.index(it) if it.part == "results" else -1
        msg = None
        if it.part == "user" and it.step in users:
            msg = users[it.step][1].text
        elif it.part == "reply" and canary_run.reply is not None:
            msg = canary_run.reply.text
        # a canary value the real request already contains can't tell anything apart
        if any(v and re.search(ts.bounded(v), real_text) for v in _canary_values(it.part, k, run, canary_run, msg)):
            stats["undecidable"] += 1
            continue
        if _same_value(it.part, k, run, canary_run):
            stats["undecidable"] += 1
        # the canary's own values are found (a partial match to an example with the real values isn't)
        found = c is not None and c.level in FOUND and bool(c.copies)
        own = {ident for _, ident, _ in c.copies} if found else set()
        tmpl = [(kind, ident, where) for kind, ident, where in (x.copies if x is not None and x.level in FOUND else ())
                if kind == "name" or ident not in own]
        real, copies = _per_request(it.copies), _per_request(tmpl)
        if found and any(n > copies[kind] for kind, n in real.items()):
            continue
        where = tmpl[0][2] if tmpl else None
        if not found and not tmpl:
            detail = ("the canary request doesn't show the canary's version of it; was it captured from "
                      "the --canary-run file?")
        elif it.part == "names" and all(kind == "name" for kind, _, _ in it.copies):
            detail = ("shown by name only, and the name is in your canary request too, so it can't be told "
                      "from your eval's own text")
        else:
            at = f" at {where['path']} in {where['packet']}" if where else ""
            detail = (f"its real value also appears in your canary request{at}, which never had it: it is "
                      "probably in your rubric or an example, so the judge may not have seen the real one")
        demote(it, where, detail)
        if it.part == "names":
            pos = items.index(it)
            for nxt in items[pos + 1:]:
                if nxt.part != "args":
                    break
                if nxt.level != "MISSING":
                    demote(nxt, where, "its call is only in your eval's own text (see the tool name line)")

    decided = [it for it in items if it.part in _DECIDED]
    # the likely mistake: the eval ran on the real run both times, so no canary value shows up anywhere
    canary_seen = any(c.level in FOUND and c.copies for c in canary_items if c.part in _DECIDED)
    if decided and not canary_seen and all(it.reason == "template_only" for it in decided if it.required):
        # said once, on the first such item, not on every line
        first = next((it for it in decided if it.reason == "template_only"), None)
        if first is not None:
            first.detail += ("; every item also appears in the canary request: did you run your eval on the "
                             "real run both times?")
    return {"template_only": stats["template_only"], "undecidable": stats["undecidable"]}


def add_blank_steps(run, items: list[Item], require: set) -> None:
    """Blank-step lines for steps whose calls are now all MISSING."""
    if "names" not in require:
        return
    names = [it for it in items if it.part == "names"]
    have = {it.step for it in items if it.part == "blank_step"}
    for step, idxs in run.call_only_steps:
        if step in have:
            continue
        if all(i < len(names) and names[i].level == "MISSING" for i in idxs):
            calls = ", ".join(f"'{run.calls[i].name}'" for i in idxs)
            items.append(Item("blank_step", step, run.calls[idxs[0]].name if len(idxs) == 1 else None, None,
                              f"blank step (step {step})", "MISSING", None,
                              f"assistant step with only tool calls ({calls}) reached the judge with none of them",
                              None, False, "not_found"))
