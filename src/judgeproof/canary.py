# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""`judgeproof input canary` (experimental): a copy of an agent run with
every value changed.

Run your eval twice in a dry run: once on the real run, once on the canary.
Content that changes with the run is the agent's trajectory; content that is
the same in both requests is the eval's own text (rubric, few-shot
examples, reference answers). `input check --canary-run --canary-packet`
uses the canary to ignore calls found only in that text.

Change only the agent run. Keep your rubric, reference answers and expected
tool calls exactly as they are, and keep reference data out of the run file.

How values change: the whole file is rewritten with one consistent map, so a
value that appears in several places (the order id in the user's message, the
call's arguments, the result and the reply; a run's derived fields such as
`parts`) gets the same canary everywhere. Each word or token keeps its shape:
letters stay letters, digits stay digits, case, punctuation and length are
kept. Dates stay valid dates, emails valid emails, and an argument with an
`enum` in the run's tool definitions gets another member. Booleans flip.
Kept as they are: keys, tool names, ids, roles, the system prompt and the
`tools` definitions. A word that happens to equal a key name ("status",
"note") changes like any other word when it is a value or in text.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import random
import re
import sys

MARKER = "judgeproof_canary"
CHANGE_ONLY_THE_RUN = ("Change only the agent run. Keep your rubric, reference answers and expected tool calls "
                       "exactly as they are.")
# A token: letters and digits, with -, _, ., @, : and / inside it (an order id, a date, an email, a URL path).
_TOKEN = re.compile(r"[A-Za-z0-9À-￿]+(?:[-_.@:/+][A-Za-z0-9À-￿]+)*")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATETIME = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?(\.\d+)?(Z|[+-]\d{2}:\d{2})?")
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
# Keys whose values are structure, not run content.
_STRUCTURE_KEYS = {"role", "type", "id", "tool_call_id", "tool_use_id", "call_id", "model", "system", "tools",
                   MARKER}
_TOP_KEEP = {"id", "about", "tools", "system", MARKER}
# Keys whose values are run data all the way down (arguments, results), even when they hold "id" or "type".
_DATA_KEYS = {"input", "arguments", "args", "content", "output", "result", "response", "parameters_used"}


def run_hash(data) -> str:
    """SHA-256 of the parsed run, so re-indenting or reordering keys in run.json doesn't invalidate a canary."""
    canon = json.dumps({k: v for k, v in data.items() if k != MARKER} if isinstance(data, dict) else data,
                       sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class Mapper:
    """One consistent real -> canary map for a whole run file."""

    def __init__(self, data, seed: int):
        self.rng = random.Random(seed)
        self.map: dict[str, str] = {}
        self.keep: set[str] = set()
        self.tool_names: set[str] = set()
        self.enums: dict[str, list] = {}
        self.real_tokens: set[str] = set()
        self._collect(data)
        self.used: set[str] = set(self.real_tokens)

    # ---------- what to keep, and the tokens of the real run ----------
    def _collect(self, data):
        def walk(node, key=None):
            if isinstance(node, dict):
                for k, v in node.items():
                    walk(v, k)
            elif isinstance(node, list):
                for v in node:
                    walk(v, key)
            elif isinstance(node, str):
                inner = _json_in(node)
                if inner is not None:
                    walk(inner, key)
                for m in _TOKEN.finditer(node):
                    self.real_tokens.add(m.group(0))
        walk(data)
        self._tool_names(data)
        self.keep |= self.tool_names
        for tool in (data.get("tools") or []) if isinstance(data, dict) else []:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            props = ((fn.get("parameters") or fn.get("input_schema") or {}).get("properties") or {})
            for name, schema in props.items():
                if isinstance(schema, dict) and isinstance(schema.get("enum"), list):
                    self.enums[name] = schema["enum"]

    def _tool_names(self, data):
        msgs = data.get("messages") if isinstance(data, dict) else data
        for m in msgs or []:
            if not isinstance(m, dict):
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                if isinstance(fn.get("name"), str):
                    self.tool_names.add(fn["name"])
            if m.get("role") in ("tool", "function") and isinstance(m.get("name"), str):
                self.tool_names.add(m["name"])
            if isinstance(m.get("content"), list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("name"), str):
                        self.tool_names.add(b["name"])
        for tool in (data.get("tools") or []) if isinstance(data, dict) else []:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            if isinstance(fn.get("name"), str):
                self.tool_names.add(fn["name"])

    # ---------- tokens ----------
    def token(self, tok: str) -> str:
        if tok in self.keep:
            return tok
        if tok not in self.map:
            self.map[tok] = self._fresh(tok)
        return self.map[tok]

    def _fresh(self, tok: str) -> str:
        for attempt in range(80):
            out = self._shape(tok)
            # avoid every token of the real run; for a 1-2 character token that may be impossible,
            # so after a while only other canaries are avoided (the check flags real collisions)
            taken = self.used if attempt < 40 or len(tok) > 2 else self.used - self.real_tokens
            if out != tok and out not in taken:
                self.used.add(out)
                return out
        return tok   # can't be made distinct: kept (the check counts it as undecidable)

    def _shape(self, tok: str) -> str:
        m = _DATETIME.fullmatch(tok)
        if m or _DATE.fullmatch(tok):
            day = datetime.date(2001, 1, 1) + datetime.timedelta(days=self.rng.randint(0, 12000))
            if not m:
                return day.isoformat()
            rest = tok[10:]
            hh, mm = self.rng.randint(0, 23), self.rng.randint(0, 59)
            return day.isoformat() + f"T{hh:02d}:{mm:02d}" + rest[6:]
        if _EMAIL.fullmatch(tok):
            local, domain = tok.split("@", 1)
            return self._chars(local) + "@" + self._chars(domain.rsplit(".", 1)[0]) + "." + domain.rsplit(".", 1)[1]
        out = self._chars(tok)
        if tok[:1].isdigit() and tok[:1] != "0" and out[:1] == "0":
            out = str(self.rng.randint(1, 9)) + out[1:]
        return out

    def _chars(self, s: str) -> str:
        out = []
        for ch in s:
            if ch.isdigit() and ch.isascii():
                out.append(self.rng.choice("0123456789"))
            elif ch.isascii() and ch.islower():
                out.append(self.rng.choice("abcdefghijklmnopqrstuvwxyz"))
            elif ch.isascii() and ch.isupper():
                out.append(self.rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
            elif ch.isalpha():   # other scripts: a nearby letter of the same script
                alt = ch
                for _ in range(10):
                    cand = chr(ord(ch) ^ self.rng.randint(1, 15))
                    if cand.isalpha():
                        alt = cand
                        break
                out.append(alt)
            else:
                out.append(ch)
        return "".join(out)

    # ---------- values ----------
    def text(self, s: str) -> str:
        if s in self.map:
            return self.map[s]
        return _TOKEN.sub(lambda m: self.token(m.group(0)), s)

    def scalar(self, v, key=None):
        if isinstance(v, bool):
            return not v
        if v is None:
            return None
        if key in self.enums and v in self.enums[key]:
            others = [e for e in self.enums[key] if e != v]
            if not others:
                return v   # a single-member enum can't change
            k = json.dumps(v)
            if k not in self.map:
                self.map[k] = json.dumps(self.rng.choice(others))
            return json.loads(self.map[k])
        if isinstance(v, (int, float)):
            s = json.dumps(v)
            out = _TOKEN.sub(lambda m: self.token(m.group(0)), s)
            try:
                value = json.loads(out)
                return float(value) if isinstance(v, float) else value
            except ValueError:
                return v
        if isinstance(v, str):
            inner = _json_in(v)
            if inner is not None:
                return json.dumps(self.data(inner), ensure_ascii=False)
            return self.text(v)
        return v

    def data(self, node, key=None):
        """A value of the run: every scalar changes, keys stay."""
        if isinstance(node, dict):
            return {k: self.data(v, k) for k, v in node.items()}
        if isinstance(node, list):
            return [self.data(v, key) for v in node]
        return self.scalar(node, key)

    def structure(self, node, key=None, top=False):
        """The run file: structure keys and the system prompt stay, everything else is data."""
        if isinstance(node, dict):
            if node.get("role") == "system":
                return node
            out = {}
            for k, v in node.items():
                if (top and k in _TOP_KEEP) or k in _STRUCTURE_KEYS:
                    out[k] = v
                elif k == "name" and isinstance(v, str) and v in self.tool_names:
                    out[k] = v
                elif k in _DATA_KEYS and isinstance(v, (dict, list)) and not _blocks(v):
                    out[k] = self.data(v, k)
                elif isinstance(v, (dict, list)):
                    out[k] = self.structure(v, k)
                else:
                    out[k] = self.scalar(v, k)
            return out
        if isinstance(node, list):
            return [self.structure(v, key) for v in node]
        return self.scalar(node, key)


def _blocks(v) -> bool:
    """A list of content blocks (Anthropic, Responses) is structure, not a data value."""
    return isinstance(v, list) and any(isinstance(b, dict) and "type" in b for b in v)


def _json_in(s: str):
    t = s.strip()
    if t[:1] in "{[" and t[-1:] in "}]":
        try:
            value = json.loads(t)
        except (json.JSONDecodeError, ValueError):
            return None
        return value if isinstance(value, (dict, list)) else None
    return None


def make_canary(data, seed: int):
    """(canary run, the real -> canary token map)."""
    mapper = Mapper(data, seed)
    out = mapper.structure(data if isinstance(data, dict) else {"messages": data}, top=True)
    out[MARKER] = {"seed": seed, "source_sha256": run_hash(data), "experimental": True}
    return out, dict(sorted(mapper.map.items()))


def suggested_out(run) -> str:
    """Where a canary of `run` goes by default: next to it, as <name>.canary.json."""
    path = pathlib.Path(run)
    return str(path.with_name(path.stem + ".canary.json"))


def _is_canary_of(path: pathlib.Path, source_sha256: str) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    marker = data.get(MARKER) if isinstance(data, dict) else None
    return isinstance(marker, dict) and marker.get("source_sha256") == source_sha256


def cmd_canary(args) -> int:
    path = pathlib.Path(args.run)
    out = pathlib.Path(args.out)
    targets = [("--out", out)] + ([("--map", pathlib.Path(args.map))] if getattr(args, "map", None) else [])
    # never write over the real run, whatever --force says
    for flag, target in targets:
        if target.resolve() == path.resolve():
            print(f"error: {flag} would overwrite --run; choose another file "
                  f"(e.g. --out {suggested_out(path)})", file=sys.stderr)
            return 2
    if len(targets) == 2 and targets[1][1].resolve() == out.resolve():
        print("error: --map and --out are the same file; choose another file for --map", file=sys.stderr)
        return 2
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"error: --run {path}: file not found", file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"error: --run {path}: not valid JSON ({exc})", file=sys.stderr)
        return 2
    messages = data.get("messages") if isinstance(data, dict) else data
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        print(f"error: --run {path}: expected a list of chat messages or an object with 'messages'", file=sys.stderr)
        return 2
    # an existing --out may be overwritten only if it is an earlier canary of this same run
    if out.exists() and not getattr(args, "force", False) and not _is_canary_of(out, run_hash(data)):
        print(f"error: --out {out} already exists and isn't a canary of {path}; choose another file "
              f"(e.g. --out {suggested_out(path)}) or add --force to replace it", file=sys.stderr)
        return 2
    canary, mapping = make_canary(data, args.seed)
    out.write_text(json.dumps(canary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if getattr(args, "map", None):
        pathlib.Path(args.map).write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: a copy of {path} with every value changed (seed {args.seed}; experimental).")
    print(CHANGE_ONLY_THE_RUN)
    print("Next: run your eval on it the same way, capture the judge's request, then add "
          f"--canary-run {args.out} --canary-packet <the captured request> to `judgeproof input check`.")
    return 0
