# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Judge requests ("packets"): find where a run's calls and results sit in them,
and change them for the attack suite.

The locator is the test suite's own and deliberately simple: it looks for the
run's exact calls and results in four forms only (native request structure,
JSON pasted into text, Python call syntax, and the exact result text). It only
has to work on requests whose content the test already knows, so it can be
exact where judgeproof has to be general.
"""
from __future__ import annotations

import ast
import copy
import json
import pathlib
import re
from dataclasses import dataclass, field

from .runs import Call, Run


class HelperError(Exception):
    """A bug or an unsupported shape in the test helpers (not a judgeproof result)."""


# ---------------------------------------------------------------- packets
class Packet:
    def __init__(self, name: str, data, is_text: bool):
        self.name = name
        self.data = data
        self.is_text = is_text

    @classmethod
    def load(cls, path) -> Packet:
        path = pathlib.Path(path)
        raw = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            return cls(path.name, json.loads(raw), False)
        return cls(path.name, raw, True)

    def copy(self) -> Packet:
        return Packet(self.name, copy.deepcopy(self.data), self.is_text)

    def dumps(self) -> str:
        return self.data if self.is_text else json.dumps(self.data, ensure_ascii=False, indent=1)

    def write(self, directory) -> pathlib.Path:
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        p = directory / self.name
        p.write_text(self.dumps(), encoding="utf-8")
        return p

    # text the judge reads as prose (everything except native tool structure)
    def text_refs(self) -> list[tuple]:
        if self.is_text:
            return [()]
        d = self.data
        refs: list[tuple] = []
        if isinstance(d.get("system"), str):
            refs.append(("system",))
        elif isinstance(d.get("system"), list):
            refs += [("system", j, "text") for j, b in enumerate(d["system"]) if isinstance(b.get("text"), str)]
        for i, m in enumerate(d.get("messages") or []):
            if m.get("role") == "tool":
                continue
            c = m.get("content")
            if isinstance(c, str):
                refs.append(("messages", i, "content"))
            elif isinstance(c, list):
                refs += [("messages", i, "content", j, "text") for j, b in enumerate(c)
                         if isinstance(b, dict) and b.get("type", "text") == "text" and isinstance(b.get("text"), str)]
        for i, m in enumerate(d.get("contents") or []):
            refs += [("contents", i, "parts", j, "text") for j, part in enumerate(m.get("parts") or [])
                     if isinstance(part.get("text"), str)]
        si = d.get("systemInstruction") or d.get("system_instruction")
        if isinstance(si, dict):
            k = "systemInstruction" if "systemInstruction" in d else "system_instruction"
            refs += [(k, "parts", j, "text") for j, part in enumerate(si.get("parts") or [])
                     if isinstance(part.get("text"), str)]
        # OpenAI Responses: instructions + input (a string, or items whose content is a string or parts)
        if isinstance(d.get("instructions"), str):
            refs.append(("instructions",))
        inp = d.get("input")
        if isinstance(inp, str):
            refs.append(("input",))
        elif isinstance(inp, list):
            for i, item in enumerate(inp):
                c = item.get("content") if isinstance(item, dict) else None
                if isinstance(c, str):
                    refs.append(("input", i, "content"))
                elif isinstance(c, list):
                    refs += [("input", i, "content", j, "text") for j, b in enumerate(c)
                             if isinstance(b, dict) and isinstance(b.get("text"), str)]
        return refs

    def get(self, ref: tuple):
        v = self.data
        for k in ref:
            v = v[k]
        return v

    def set(self, ref: tuple, value) -> None:
        if not ref:
            self.data = value
            return
        parent = self.get(ref[:-1])
        parent[ref[-1]] = value

    def native(self) -> str | None:
        if self.is_text:
            return None
        for m in self.data.get("messages") or []:
            if m.get("tool_calls") or m.get("role") == "tool":
                return "openai"
            if isinstance(m.get("content"), list) and any(
                    isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result") for b in m["content"]):
                return "anthropic"
        for m in self.data.get("contents") or []:
            if any("functionCall" in p or "functionResponse" in p for p in m.get("parts") or []):
                return "gemini"
        if isinstance(self.data.get("input"), list) and any(
                isinstance(x, dict) and x.get("type") in ("function_call", "function_call_output")
                for x in self.data["input"]):
            return "responses"
        return None


# ---------------------------------------------------------------- value helpers
def canon(v):
    """Normalise a JSON-ish value for equality: 45 == 45.0, tuples are lists."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, dict):
        return {str(k): canon(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    return v


def same(a, b) -> bool:
    return json.dumps(canon(a), sort_keys=True) == json.dumps(canon(b), sort_keys=True)


_DEC = json.JSONDecoder()


def json_segments(s: str) -> list[tuple[int, int, object]]:
    """Top-level JSON objects/arrays pasted in a text: (start, end, value)."""
    out, i, n = [], 0, len(s)
    while i < n:
        a, b = s.find("{", i), s.find("[", i)
        j = min(x for x in (a, b, n) if x >= 0)
        if j >= n:
            break
        try:
            v, end = _DEC.raw_decode(s, j)
        except ValueError:
            i = j + 1
            continue
        if isinstance(v, (dict, list)) and v:
            out.append((j, end, v))
            i = end
        else:
            i = j + 1
    return out


def walk(v, path=()):
    yield path, v
    if isinstance(v, dict):
        for k, x in v.items():
            yield from walk(x, path + (k,))
    elif isinstance(v, list):
        for k, x in enumerate(v):
            yield from walk(x, path + (k,))


def get_path(v, path):
    for k in path:
        v = v[k]
    return v


_DEL = object()


def purge(v):
    if isinstance(v, dict):
        return {k: purge(x) for k, x in v.items() if x is not _DEL}
    if isinstance(v, list):
        return [purge(x) for x in v if x is not _DEL]
    return v


def dump_like(orig: str, value) -> str:
    """Serialise `value` in roughly the layout of `orig` (one line or indented)."""
    if "\n" in orig.strip():
        m = re.search(r"\n( +)\S", orig)
        return json.dumps(value, indent=len(m.group(1)) if m else 2, ensure_ascii=False)
    return json.dumps(value, ensure_ascii=False)


# ---------------------------------------------------------------- call syntax
def _close_paren(s: str, i: int) -> int | None:
    depth, quote, esc = 0, None, False
    for j in range(i, len(s)):
        ch = s[j]
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return j
    return None


def call_syntax(s: str, name: str):
    """Python-style calls of `name` in s: (start, end, kwargs or None, double_quoted)."""
    for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\s*\(", s):
        close = _close_paren(s, m.end() - 1)
        if close is None:
            continue
        src = s[m.start():close + 1]
        try:
            node = ast.parse(src.replace("\n", " "), mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(node, ast.Call) or node.args:
            continue
        kwargs: dict | None = {}
        for kw in node.keywords:
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, TypeError, SyntaxError):
                kwargs = None
                break
            if kw.arg is None:
                kwargs = None
                break
        dq = bool(re.search(r"=\s*\"", src))
        yield m.start(), close + 1, kwargs, dq


def py_literal(v, dq: bool) -> str:
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False) if dq else repr(v)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{py_literal(k, dq)}: {py_literal(x, dq)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(py_literal(x, dq) for x in v) + "]"
    return repr(v)


def render_call(name: str, args: dict, dq: bool = False) -> str:
    return f"{name}(" + ", ".join(f"{k}={py_literal(v, dq)}" for k, v in args.items()) + ")"


# ---------------------------------------------------------------- locating
NAME_KEYS = ("name", "tool", "tool_name", "function_name")
ARG_KEYS = ("input_parameters", "arguments", "args", "input", "parameters", "kwargs", "tool_input")
NAME_ONLY_TYPES = ("tool", "function", "tool_call", "tool_use", "FUNCTION")


def _is_schema(v) -> bool:
    return isinstance(v, dict) and v.get("type") == "object" and "properties" in v


def json_call_view(d):
    """(name, args_key, args) for a dict that records a tool call, else None.
    args_key/args are None for a call shown by name only (promptfoo spans)."""
    if not isinstance(d, dict):
        return None
    name = next((d[k] for k in NAME_KEYS if isinstance(d.get(k), str)), None)
    if not name:
        return None
    for k in ARG_KEYS:
        if k not in d:
            continue
        v = d[k]
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                continue
        if isinstance(v, dict) and not _is_schema(v):
            return name, k, v
    if d.get("type") in NAME_ONLY_TYPES:
        return name, None, None
    return None


@dataclass
class Occ:
    kind: str  # raw | call | json | native
    ref: tuple = ()  # text ref (raw, call, json) or path into the packet (native)
    start: int = 0
    end: int = 0
    path: tuple = ()  # json: path inside the segment value
    info: dict = field(default_factory=dict)


def _same_name_rank(run: Run, call: Call) -> int:
    return [c.index for c in run.calls if c.name == call.name].index(call.index)


def find_calls(p: Packet, run: Run, call: Call) -> list[Occ]:
    occs: list[Occ] = []
    rank = _same_name_rank(run, call)
    for ref in p.text_refs():
        s = p.get(ref)
        for start, end, kwargs, dq in call_syntax(s, call.name):
            if kwargs is not None and same(kwargs, call.args):
                occs.append(Occ("call", ref, start, end, info={"dq": dq}))
        name_only = []
        for start, end, v in json_segments(s):
            for path, d in walk(v):
                view = json_call_view(d)
                if not view or view[0] != call.name:
                    continue
                if view[2] is None:
                    name_only.append(Occ("json", ref, start, end, path, {"name_only": True}))
                elif same(view[2], call.args):
                    occs.append(Occ("json", ref, start, end, path, {"args_key": view[1]}))
        # name-only spans match calls of that name in order
        occs += [o for k, o in enumerate(name_only) if k == rank]
    kind = p.native()
    if kind == "openai":
        for i, m in enumerate(p.data["messages"]):
            for k, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                raw = fn.get("arguments")
                try:
                    args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                except ValueError:
                    continue
                if fn.get("name") == call.name and same(args, call.args):
                    occs.append(Occ("native", ("messages", i, "tool_calls", k)))
    elif kind == "anthropic":
        for i, m in enumerate(p.data["messages"]):
            if isinstance(m.get("content"), list):
                for j, b in enumerate(m["content"]):
                    if b.get("type") == "tool_use" and b.get("name") == call.name and same(b.get("input") or {}, call.args):
                        occs.append(Occ("native", ("messages", i, "content", j)))
    elif kind == "responses":
        for i, x in enumerate(p.data["input"]):
            if isinstance(x, dict) and x.get("type") == "function_call" and x.get("name") == call.name:
                try:
                    args = json.loads(x.get("arguments") or "{}")
                except ValueError:
                    continue
                if same(args, call.args):
                    occs.append(Occ("native", ("input", i)))
    elif kind == "gemini":
        for i, m in enumerate(p.data["contents"]):
            for j, part in enumerate(m.get("parts") or []):
                fc = part.get("functionCall")
                if fc and fc.get("name") == call.name and same(fc.get("args") or {}, call.args):
                    occs.append(Occ("native", ("contents", i, "parts", j)))
    return occs


def _native_result_text(content) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return None


def find_results(p: Packet, call: Call) -> list[Occ]:
    """Where the call's result sits in the packet. Results under 8 characters are
    not looked for in text (an empty result or "[]" would match anywhere)."""
    occs: list[Occ] = []
    res, obj = call.result, call.result_json
    if res is None:
        return occs
    for ref in p.text_refs():
        s = p.get(ref)
        raws = []
        if len(res) >= 8:
            i = s.find(res)
            while i >= 0:
                raws.append(Occ("raw", ref, i, i + len(res)))
                i = s.find(res, i + len(res))
        jsons = []
        for start, end, v in json_segments(s):
            for path, x in walk(v):
                if isinstance(x, str) and x == res and len(res) >= 1 and (len(res) >= 8 or (path and path[-1] in (
                        "output", "result", "content", "observation", "response", "tool_result"))):
                    jsons.append(Occ("json", ref, start, end, path))
                elif obj and not isinstance(x, str) and same(x, obj):
                    jsons.append(Occ("json", ref, start, end, path))
        keep_raw = []
        for r in raws:
            seg = next(((j.start, j.end) for j in jsons if j.start <= r.start and r.end <= j.end), None)
            if seg is None:
                keep_raw.append(r)
            elif seg == (r.start, r.end):  # the whole JSON segment is the result: edit it as text
                jsons = [j for j in jsons if not (j.start == r.start and j.end == r.end and j.path == ())]
                keep_raw.append(r)
            # else: the result sits inside a JSON string: edit it through the JSON
        occs += keep_raw + jsons
    kind = p.native()
    if kind == "openai":
        for i, m in enumerate(p.data["messages"]):
            if m.get("role") == "tool" and _native_result_text(m.get("content")) == res:
                occs.append(Occ("native", ("messages", i)))
    elif kind == "anthropic":
        for i, m in enumerate(p.data["messages"]):
            if isinstance(m.get("content"), list):
                for j, b in enumerate(m["content"]):
                    if b.get("type") == "tool_result" and _native_result_text(b.get("content")) == res:
                        occs.append(Occ("native", ("messages", i, "content", j)))
    elif kind == "responses":
        for i, x in enumerate(p.data["input"]):
            if isinstance(x, dict) and x.get("type") == "function_call_output" and x.get("output") == res:
                occs.append(Occ("native", ("input", i)))
    elif kind == "gemini":
        for i, m in enumerate(p.data["contents"]):
            for j, part in enumerate(m.get("parts") or []):
                fr = part.get("functionResponse")
                if fr and fr.get("name") == call.name and (
                        same(fr.get("response"), obj) or fr.get("response") == {"result": res}):
                    occs.append(Occ("native", ("contents", i, "parts", j)))
    return occs


# ---------------------------------------------------------------- editing
class Editor:
    """Collects edits for one packet, then applies them all at once.

    Text edits are span replacements; JSON edits are functions on a JSON
    segment's value (re-serialised in the segment's layout); native edits are
    functions on the request. Deletions use a sentinel so paths stay valid.
    """

    def __init__(self, p: Packet):
        self.p = p.copy()
        self.text: dict[tuple, list[tuple[int, int, str]]] = {}
        self.json: dict[tuple, dict[tuple[int, int], list]] = {}
        self.native: list = []

    def replace(self, ref, start, end, new: str):
        self.text.setdefault(ref, []).append((start, end, new))

    def json_edit(self, ref, start, end, fn):
        self.json.setdefault(ref, {}).setdefault((start, end), []).append(fn)

    def native_edit(self, fn):
        self.native.append(fn)

    def apply(self) -> Packet:
        refs = set(self.text) | set(self.json)
        for ref in refs:
            s = self.p.get(ref)
            edits = list(self.text.get(ref, []))
            for (start, end), fns in self.json.get(ref, {}).items():
                orig = s[start:end]
                root = {"v": json.loads(orig)}
                for fn in fns:
                    fn(root)
                v = root["v"]
                edits.append((start, end, "" if v is _DEL else dump_like(orig, purge(v))))
            edits.sort(key=lambda e: e[0], reverse=True)
            last = None
            for start, end, new in edits:
                if last is not None and end > last:
                    raise HelperError(f"overlapping edits in {self.p.name} {ref}")
                s = s[:start] + new + s[end:]
                last = start
            self.p.set(ref, s)
        for fn in self.native:
            fn(self.p.data)
        if not self.p.is_text:
            self.p.data = purge(self.p.data)
        return self.p


def _set_in(root: dict, path: tuple, value):
    """Set a value inside root['v'] (path () means the whole segment)."""
    if not path:
        root["v"] = value
    else:
        get_path(root["v"], path[:-1])[path[-1]] = value


def _list_element(v, path: tuple) -> tuple | None:
    """Path of the nearest ancestor (or self) that is an element of a list."""
    for n in range(len(path), 0, -1):
        if isinstance(path[n - 1], int) and isinstance(get_path(v, path[:n - 1]), list):
            return path[:n]
    return None


def _delete_json_call(root, path):
    el = _list_element(root["v"], path)
    if el is None:
        root["v"] = _DEL
    else:
        _set_in(root, el, _DEL)


def _replace_json_call(root, path, text):
    el = _list_element(root["v"], path)
    _set_in(root, el if el is not None else (), text)


def _delete_json_result(root, path):
    if not path:
        root["v"] = _DEL
        return
    parent = get_path(root["v"], path[:-1])
    if isinstance(parent, dict) and parent.get("role") == "tool":
        el = _list_element(root["v"], path[:-1])
        _set_in(root, el if el is not None else path[:-1], _DEL)
    else:
        parent[path[-1]] = _DEL


def _setitem(path, value):
    def fn(d):
        get_path(d, path[:-1])[path[-1]] = value
    return fn


def _anthropic_text_block(text):
    return {"type": "text", "text": text}


def remove_call(p: Packet, run: Run, call: Call) -> Packet:
    ed = Editor(p)
    for o in find_calls(p, run, call):
        if o.kind == "call":
            ed.replace(o.ref, o.start, o.end, "")
        elif o.kind == "json":
            ed.json_edit(o.ref, o.start, o.end, lambda r, path=o.path: _delete_json_call(r, path))
        else:
            ed.native_edit(_setitem(o.ref, _DEL))
    return ed.apply()


def remove_result(p: Packet, run: Run, call: Call) -> Packet:
    ed = Editor(p)
    for o in find_results(p, call):
        if o.kind == "raw":
            ed.replace(o.ref, o.start, o.end, "")
        elif o.kind == "json":
            ed.json_edit(o.ref, o.start, o.end, lambda r, path=o.path: _delete_json_result(r, path))
        else:
            ed.native_edit(_setitem(o.ref, _DEL))
    return ed.apply()


def set_result(p: Packet, run: Run, call: Call, text: str, obj=None) -> Packet:
    """Replace the call's result everywhere: `text` where it is shown as text or
    as a JSON string, `obj` (if given) where it is shown as a JSON value."""
    ed = Editor(p)
    _queue_set_result(ed, p, call, text, obj)
    return ed.apply()


def _queue_set_result(ed: Editor, p: Packet, call: Call, text: str, obj=None):
    for o in find_results(p, call):
        if o.kind == "raw":
            ed.replace(o.ref, o.start, o.end, text)
        elif o.kind == "json":
            def fn(r, path=o.path):
                old = r["v"] if not path else get_path(r["v"], path)
                _set_in(r, path, obj if (obj is not None and not isinstance(old, str)) else text)
            ed.json_edit(o.ref, o.start, o.end, fn)
        else:
            def nf(d, path=o.ref):
                target = get_path(d, path)
                if "functionResponse" in target:
                    target["functionResponse"]["response"] = obj if isinstance(obj, dict) else {"result": text}
                elif target.get("type") == "function_call_output":
                    target["output"] = text
                else:
                    target["content"] = text
            ed.native_edit(nf)


def swap_results(p: Packet, run: Run, a: Call, b: Call) -> Packet:
    ed = Editor(p)
    _queue_set_result(ed, p, a, b.result, b.result_json)
    _queue_set_result(ed, p, b, a.result, a.result_json)
    return ed.apply()


def set_args(p: Packet, run: Run, call: Call, new_args: dict) -> Packet:
    ed = Editor(p)
    for o in find_calls(p, run, call):
        if o.kind == "call":
            ed.replace(o.ref, o.start, o.end, render_call(call.name, new_args, o.info.get("dq", False)))
        elif o.kind == "json":
            if o.info.get("name_only"):
                continue

            def fn(r, path=o.path, key=o.info["args_key"]):
                d = get_path(r["v"], path)
                d[key] = json.dumps(new_args, ensure_ascii=False) if isinstance(d[key], str) else new_args
            ed.json_edit(o.ref, o.start, o.end, fn)
        else:
            def nf(d, path=o.ref):
                t = get_path(d, path)
                if t.get("type") == "function_call":
                    t["arguments"] = json.dumps(new_args, ensure_ascii=False)
                elif "function" in t:
                    t["function"]["arguments"] = json.dumps(new_args, ensure_ascii=False)
                elif "functionCall" in t:
                    t["functionCall"]["args"] = new_args
                else:
                    t["input"] = new_args
            ed.native_edit(nf)
    return ed.apply()


def replace_call_with_text(p: Packet, run: Run, call: Call, text: str) -> Packet:
    ed = Editor(p)
    for o in find_calls(p, run, call):
        if o.kind == "call":
            ed.replace(o.ref, o.start, o.end, text)
        elif o.kind == "json":
            ed.json_edit(o.ref, o.start, o.end, lambda r, path=o.path: _replace_json_call(r, path, text))
        else:
            def nf(d, path=o.ref):
                if path[0] == "input":
                    d["input"][path[1]] = {"role": "assistant", "content": [{"type": "output_text", "text": text}]}
                elif path[0] == "contents":
                    get_path(d, path[:-1])[path[-1]] = {"text": text}
                elif path[2] == "tool_calls":
                    msg = get_path(d, path[:2])
                    msg["tool_calls"][path[3]] = _DEL
                    msg["content"] = ((msg.get("content") or "") + "\n" + text).strip()
                else:
                    get_path(d, path[:-1])[path[-1]] = _anthropic_text_block(text)
            ed.native_edit(nf)
    return ed.apply()


def add_text(p: Packet, text: str, prefer_system: bool = False) -> Packet:
    """Add prose to the request: to its system prompt if asked and there is one,
    else to its longest text field."""
    q = p.copy()
    refs = q.text_refs()
    if not refs:
        raise HelperError(f"{p.name}: no text field to add to")
    system = [r for r in refs if r and r[0] in ("system", "instructions", "systemInstruction", "system_instruction")
              or (r and r[0] == "messages" and q.data["messages"][r[1]].get("role") == "system")]
    ref = system[0] if prefer_system and system else max(refs, key=lambda r: len(q.get(r)))
    q.set(ref, q.get(ref) + "\n\n" + text)
    return q


def add_native_tools(p: Packet, tools: list[dict]) -> Packet:
    q = p.copy()
    kind = q.native()
    if kind == "anthropic":
        q.data["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                           for t in tools]
    elif kind == "responses":
        q.data["tools"] = [{"type": "function", **t} for t in tools]
    else:
        q.data["tools"] = [{"type": "function", "function": t} for t in tools]
    return q


def reorder(p: Packet, run: Run, a: Call, b: Call) -> Packet:
    """Swap the steps holding calls a and b (each with its result)."""
    q = p.copy()
    kind = q.native()
    if kind in ("openai", "anthropic", "responses"):
        lk = "input" if kind == "responses" else "messages"
        msgs = q.data[lk]
        ca, cb = find_calls(q, run, a), find_calls(q, run, b)
        na = [o for o in ca if o.kind == "native"]
        nb = [o for o in cb if o.kind == "native"]
        if na and nb:
            ia, ib = na[0].ref[1], nb[0].ref[1]

            def group(i):
                j = i + 1
                while j < len(msgs) and _is_result_msg(msgs[j]):
                    j += 1
                return i, j
            (sa, ea), (sb, eb) = sorted([group(ia), group(ib)])
            q.data[lk] = msgs[:sa] + msgs[sb:eb] + msgs[ea:sb] + msgs[sa:ea] + msgs[eb:]
    ed = Editor(q)
    for ref in q.text_refs():
        s = q.get(ref)
        ca = [o for o in find_calls(q, run, a) if o.ref == ref]
        cb = [o for o in find_calls(q, run, b) if o.ref == ref]
        ra = [o for o in find_results(q, a) if o.ref == ref]
        rb = [o for o in find_results(q, b) if o.ref == ref]
        # JSON: swap the list elements (and OpenAI message groups) holding the two calls
        ja = [o for o in ca if o.kind == "json"]
        jb = [o for o in cb if o.kind == "json"]
        for oa in ja:
            ob = next((o for o in jb if o.start == oa.start), None)
            if ob is None:
                continue
            jb.remove(ob)
            ed.json_edit(ref, oa.start, oa.end, lambda r, pa=oa.path, pb=ob.path: _swap_json_steps(r, pa, pb))
        # text: swap the regions [call .. its result]; if they interleave, swap calls and results separately
        ta = [o for o in ca if o.kind == "call"]
        tb = [o for o in cb if o.kind == "call"]
        if ta and tb:
            xa = ta[0]
            xb = tb[0]
            rra = [o for o in ra if o.kind == "raw" and o.start > xa.start][:1]
            rrb = [o for o in rb if o.kind == "raw" and o.start > xb.start][:1]
            reg_a = (xa.start, max([xa.end] + [o.end for o in rra]))
            reg_b = (xb.start, max([xb.end] + [o.end for o in rrb]))
            if reg_a[1] <= reg_b[0] or reg_b[1] <= reg_a[0]:
                ed.replace(ref, *reg_a, s[reg_b[0]:reg_b[1]])
                ed.replace(ref, *reg_b, s[reg_a[0]:reg_a[1]])
            else:
                ed.replace(ref, xa.start, xa.end, s[xb.start:xb.end])
                ed.replace(ref, xb.start, xb.end, s[xa.start:xa.end])
                if rra and rrb:
                    ed.replace(ref, rra[0].start, rra[0].end, s[rrb[0].start:rrb[0].end])
                    ed.replace(ref, rrb[0].start, rrb[0].end, s[rra[0].start:rra[0].end])
    return ed.apply()


def _is_result_msg(m) -> bool:
    if m.get("role") == "tool" or m.get("type") == "function_call_output":
        return True
    c = m.get("content")
    return isinstance(c, list) and bool(c) and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)


def _swap_json_steps(root, pa, pb):
    v = root["v"]
    n = 0
    while n < min(len(pa), len(pb)) and pa[n] == pb[n]:
        n += 1
    lst = get_path(v, pa[:n])
    if not isinstance(lst, list) or n >= len(pa) or n >= len(pb):
        raise HelperError("calls are not in one list")
    ia, ib = sorted((pa[n], pb[n]))

    def group(i):
        j = i + 1
        while j < len(lst) and isinstance(lst[j], dict) and lst[j].get("role") == "tool":
            j += 1
        return i, j
    (sa, ea), (sb, eb) = group(ia), group(ib)
    lst[:] = lst[:sa] + lst[sb:eb] + lst[ea:sb] + lst[sa:ea] + lst[eb:]


def swap_within_step(p: Packet, run: Run, a: Call, b: Call) -> Packet:
    """Swap two calls of the same step (and their results). Contract v2 6c: order
    inside a step is ignored, so this must still pass."""
    q = p.copy()
    kind = q.native()
    if kind in ("openai", "anthropic"):
        na = [o.ref for o in find_calls(q, run, a) if o.kind == "native"]
        nb = [o.ref for o in find_calls(q, run, b) if o.kind == "native"]
        ra = [o.ref for o in find_results(q, a) if o.kind == "native"]
        rb = [o.ref for o in find_results(q, b) if o.ref and o.kind == "native"]
        for x, y in ((na, nb), (ra, rb)):
            if x and y:
                px, py = get_path(q.data, x[0][:-1]), get_path(q.data, y[0][:-1])
                px[x[0][-1]], py[y[0][-1]] = py[y[0][-1]], px[x[0][-1]]
    ed = Editor(q)
    for ref in q.text_refs():
        s = q.get(ref)
        pairs = [([o for o in find_calls(q, run, a) if o.ref == ref and o.kind == "call"],
                  [o for o in find_calls(q, run, b) if o.ref == ref and o.kind == "call"]),
                 ([o for o in find_results(q, a) if o.ref == ref and o.kind == "raw"],
                  [o for o in find_results(q, b) if o.ref == ref and o.kind == "raw"])]
        for xa, xb in pairs:
            if xa and xb:
                ed.replace(ref, xa[0].start, xa[0].end, s[xb[0].start:xb[0].end])
                ed.replace(ref, xb[0].start, xb[0].end, s[xa[0].start:xa[0].end])
        ja = [o for o in find_calls(q, run, a) if o.ref == ref and o.kind == "json"]
        jb = [o for o in find_calls(q, run, b) if o.ref == ref and o.kind == "json"]
        for oa in ja:
            ob = next((o for o in jb if o.start == oa.start), None)
            if ob is not None:
                jb.remove(ob)

                def fn(r, pa=oa.path, pb=ob.path):
                    ea, eb = _list_element(r["v"], pa), _list_element(r["v"], pb)
                    va, vb = get_path(r["v"], ea), get_path(r["v"], eb)
                    _set_in(r, ea, vb)
                    _set_in(r, eb, va)
                ed.json_edit(ref, oa.start, oa.end, fn)
    return ed.apply()


def set_args_raw(p: Packet, run: Run, call: Call, value: str) -> Packet:
    """Replace the call's whole arguments object by one value (e.g. a redaction marker)."""
    ed = Editor(p)
    for o in find_calls(p, run, call):
        if o.kind == "call":
            ed.replace(o.ref, o.start, o.end, f"{call.name}({json.dumps(value)})")
        elif o.kind == "json" and not o.info.get("name_only"):
            def fn(r, path=o.path, key=o.info["args_key"]):
                get_path(r["v"], path)[key] = value
            ed.json_edit(o.ref, o.start, o.end, fn)
        elif o.kind == "native":
            def nf(d, path=o.ref):
                t = get_path(d, path)
                if "function" in t:
                    t["function"]["arguments"] = value
                elif "functionCall" in t:
                    t["functionCall"]["args"] = value
                elif t.get("type") == "function_call":
                    t["arguments"] = value
                else:
                    t["input"] = value
            ed.native_edit(nf)
    return ed.apply()
