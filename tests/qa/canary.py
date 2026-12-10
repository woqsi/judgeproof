# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The test suite's own canary of a run, and of a judge request (for the
template-diff proposal, woqsi/ops#15). Written from the proposal only.

A canary run has every value changed, with the same shape: digits stay digits,
letters stay letters (case kept), CJK characters stay in their block,
punctuation and spacing are kept, numbers keep their digit count, booleans
flip, null stays null. Equal values map to equal canaries everywhere, so the
order id in the user message and in the call stay the same canary.

`canary_packet` builds the request the eval would have sent for the canary
run: every call and result re-rendered with canary values in place, and the
user message and reply replaced. Text that is not from the run (the rubric, a
few-shot example) is left alone: that is the template.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import random

from . import packets as pk
from .runs import Run, read_run

_BLOCKS = [(0x3041, 0x3096), (0x30A1, 0x30FA), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3)]


def _swap_char(ch: str, rng: random.Random) -> str:
    if ch.isascii() and ch.isdigit():
        return rng.choice("0123456789")
    if ch.isascii() and ch.isalpha():
        c = rng.choice("abcdefghijklmnopqrstuvwxyz")
        return c.upper() if ch.isupper() else c
    o = ord(ch)
    for lo, hi in _BLOCKS:
        if lo <= o <= hi:
            return chr(rng.randint(lo, hi))
    return ch  # punctuation, spaces, emoji: kept


class Canary:
    def __init__(self, seed: int, avoid: str):
        self.rng = random.Random(seed)
        self.avoid = avoid  # the real run's text: a canary must not occur in it
        self.strings: dict[str, str] = {}
        self.numbers: dict = {}

    def string(self, s: str) -> str:
        if s in self.strings:
            return self.strings[s]
        if not any(ch.isalnum() for ch in s):
            self.strings[s] = s
            return s
        for _ in range(50):
            out = "".join(_swap_char(ch, self.rng) for ch in s)
            if out != s and (len(out) < 4 or out not in self.avoid):
                break
        self.strings[s] = out
        return out

    def number(self, v):
        """Same sign, same digit count (and decimal places), different value."""
        if v in self.numbers:
            return self.numbers[v]
        text = repr(v)
        out = v
        for _ in range(50):
            chars, first = [], True
            for c in text:
                if c.isdigit():
                    lead = first and len(text.lstrip("-").split(".")[0]) > 1
                    chars.append(self.rng.choice("123456789" if lead else "0123456789"))
                    first = False
                else:
                    chars.append(c)
            out = type(v)("".join(chars))
            if out != v:
                break
        self.numbers[v] = out
        return out

    def value(self, v):
        if isinstance(v, bool):
            return not v
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return self.number(v)
        if isinstance(v, str):
            return self.string(v)
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if isinstance(v, dict):
            return {k: self.value(x) for k, x in v.items()}
        return v

    def text_or_json(self, text: str) -> str:
        """A tool result string: JSON keeps its keys and layout, text is changed character by character."""
        try:
            obj = json.loads(text)
        except ValueError:
            return self.string(text)
        if isinstance(obj, (dict, list)):
            return json.dumps(self.value(obj), ensure_ascii=not any(ord(c) > 127 for c in text))
        return self.string(text)


def parsed_sha256(data) -> str:
    """The run's hash as decided on #15: SHA-256 of the parsed run, so re-indenting run.json doesn't matter."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


_KEEP_KEYS = {"name", "id", "tool_call_id", "tool_use_id", "role", "type"}


def canary_run(run_path: pathlib.Path, seed: int = 7, keep: dict | None = None) -> tuple[dict, Canary]:
    """The canary copy of a run file (#15 decision): every value changed with one consistent mapping across the
    whole file (messages and derived fields such as `parts`); keys, tool names, ids, the system prompt and the
    `tools` definitions kept. `keep` maps argument keys to values the canary leaves unchanged (an enum)."""
    raw = pathlib.Path(run_path).read_bytes()
    data = json.loads(raw)
    cn = Canary(seed, raw.decode("utf-8"))
    keep = keep or {}
    msgs = data if isinstance(data, list) else data["messages"]
    out = copy.deepcopy(msgs)

    def args(a: dict) -> dict:
        return {k: (v if keep.get(k) == v else cn.value(v)) for k, v in a.items()}
    for m in out:
        c = m.get("content")
        if m.get("role") == "system":
            continue
        if m.get("role") == "tool":
            m["content"] = cn.text_or_json(c)
        elif isinstance(c, str) and c:
            m["content"] = cn.string(c)
        elif isinstance(c, list):
            for b in c:
                if b.get("type") == "text":
                    b["text"] = cn.string(b["text"])
                elif b.get("type") == "tool_use":
                    b["input"] = args(b.get("input") or {})
                elif b.get("type") == "tool_result" and isinstance(b.get("content"), str):
                    b["content"] = cn.text_or_json(b["content"]) if b["content"] else ""
        for tc in m.get("tool_calls") or []:
            fn = tc["function"]
            fn["arguments"] = json.dumps(args(json.loads(fn["arguments"] or "{}")), ensure_ascii=False)
    result = out if isinstance(data, list) else {**data, "messages": out}
    if isinstance(result, dict):
        def derived(v, key=None):  # the same mapping for values repeated outside `messages`
            if key in _KEEP_KEYS or key == "system":
                return v
            if isinstance(v, dict):
                return {k: (args(x) if k == "arguments" and isinstance(x, dict) else
                            cn.text_or_json(x) if k == "result" and isinstance(x, str) else derived(x, k))
                        for k, x in v.items()}
            if isinstance(v, list):
                return [derived(x, key) for x in v]
            return cn.value(v) if isinstance(v, (str, int, float)) and not isinstance(v, bool) else v
        if "parts" in result:
            result["parts"] = derived(result["parts"])
        result["judgeproof_canary"] = {"seed": seed, "source_sha256": parsed_sha256(data)}
    return result, cn


def canary_packet(p: pk.Packet, run: Run, crun: Run) -> pk.Packet:
    """The judge request for the canary run: calls and results re-rendered with canary values,
    user message and reply replaced. Everything else (the template) unchanged."""
    q = p.copy()
    for rc, cc in zip(run.calls, crun.calls):
        if pk.find_results(q, rc):
            q = pk.set_result(q, run, rc, cc.result, cc.result_json)
        elif rc.result and len(rc.result) >= 200:
            q = _swap_shown_prefix(q, rc.result, cc.result)
        if any(not o.info.get("name_only") for o in pk.find_calls(q, run, rc)):
            q = pk.set_args(q, run, rc, cc.args)
    pairs = [(run.user, crun.user), (run.reply, crun.reply)]
    for ref in q.text_refs():
        s = q.get(ref)
        for real, can in pairs:
            if real:
                s = s.replace(real, can).replace(json.dumps(real, ensure_ascii=False)[1:-1],
                                                 json.dumps(can, ensure_ascii=False)[1:-1])
        q.set(ref, s)
    if not q.is_text:  # native messages hold the user message / reply as their own strings
        for path, v in list(pk.walk(q.data)):
            if isinstance(v, str) and path:
                for real, can in pairs:
                    if real and v == real:
                        pk.get_path(q.data, path[:-1])[path[-1]] = can
    return q


def _swap_shown_prefix(q: pk.Packet, real: str, canary: str) -> pk.Packet:
    """A result the request shows only in part (cut): replace the shown prefix of the real result with the
    same-length prefix of its canary (the canary keeps every character's position)."""
    for ref in q.text_refs():
        s = q.get(ref)
        at = s.find(real[:200])
        if at < 0:
            continue
        n = 200
        while n < len(real) and at + n < len(s) and s[at + n] == real[n]:
            n += 1
        q.set(ref, s[:at] + canary[:n] + s[at + n:])
    return q


def write_canary(run_path, out_path, seed: int = 7, keep: dict | None = None) -> tuple[Run, Run]:
    data, _ = canary_run(run_path, seed, keep)
    out_path = pathlib.Path(out_path)
    out_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return read_run(run_path), read_run(out_path)
