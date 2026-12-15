# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Judge-request extractors: find the tool calls and results a judge was shown.

Layers, each tagging what it finds with its name:
  a. native       structure in the request body: OpenAI `tool_calls` / `tool`
                  messages, Anthropic `tool_use` / `tool_result`, Gemini
                  `functionCall` / `functionResponse`, Responses items.
  b. json         JSON pasted into the prompt text, found by a bracket scan and
                  parsed (one level of escaped JSON too, as DeepEval sends it;
                  Python reprs via `ast.literal_eval`). A tool *definition*
                  (a name plus a parameter schema) is not a call.
  c. call_syntax  `name(k='v', ...)` parsed with Python's `ast`
                  (Inspect, Opik `Action: ...`, Phoenix `<tool_call>`).
  d. labelled     result blocks (`Observation:`, `Tool (name):`,
                  `<tool_result>`), linked to the calls they follow.
  e. text         what no layer could parse is left as text for the
                  0.1.2 search engine (see textsearch.py).
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
from dataclasses import dataclass, field

from .events import EXTRACTOR_RANK, Call, Result, content_text, parse_args, parse_json_value
from .textsearch import normalise

# Request-body keys that hold what the judge reads. Everything else (model,
# temperature, the judge's own `tools`) is configuration.
# Request-body fields the model reads as its prompt. A find anywhere else in
# the body is capped at FOUND_IN_TEXT: the API receives it, the model may not.
_TEXT_KEYS = ("messages", "input", "instructions", "prompt", "system", "contents", "systemInstruction",
              "system_instruction")
_SKIP_KEYS = {"model", "temperature", "seed", "stream", "n", "top_p", "max_tokens", "response_format",
              "tools", "tool_choice", "stop", "logprobs", "metadata", "generationConfig", "safetySettings"}

_NAME_KEYS = ("name", "tool", "tool_name", "toolName", "function_name", "functionName", "action", "gen_ai.tool.name")
_ARG_KEYS = ("arguments", "args", "input", "input_parameters", "inputParameters", "parameters", "params", "kwargs",
             "tool_input", "toolInput", "action_input", "gen_ai.tool.call.arguments")
_OUT_KEYS = ("output", "result", "response", "observation", "return_value", "tool_output", "toolOutput",
             "gen_ai.tool.call.result")
_CALL_TYPES = {"tool", "function", "tool_call", "tool_use", "function_call", "tool-call", "toolcall"}
_SCHEMA_KEYS = ("parameters", "input_schema", "inputSchema", "parametersJsonSchema", "parameters_json_schema")
_WRAPPERS = ("inputParameters", "input_parameters", "arguments", "args", "kwargs")

_MAX_SPAN = 2_000_000


@dataclass
class Packet:
    """Everything one judge packet showed, as events plus leftover text."""
    path: str
    calls: list = field(default_factory=list)
    results: list = field(default_factory=list)
    # whole string values isolated by a parser: (text, extractor, path, pos)
    fields: list = field(default_factory=list)
    # every text piece: (text, path)
    pieces: list = field(default_factory=list)
    full_text: str = ""      # all text, normalised (for user / reply search)
    unparsed: str = ""       # text no parser read, normalised
    leftover: str = ""       # the same, when layer e is on (else empty)
    definitions: int = 0
    definition_names: set = field(default_factory=set)   # tools seen only as definitions
    is_body: bool = False    # a JSON request body (not a rendered .txt prompt)
    # JSON blocks that looked like JSON but couldn't be parsed (likely cut): (path, char)
    broken_blobs: list = field(default_factory=list)
    # for each piece: (role, path of the message that holds it), or None when the request has no roles
    piece_roles: list = field(default_factory=list)

    def trusted(self, path: str | None) -> bool:
        """Whether a find at this path is in a field the model reads as its prompt."""
        if not self.is_body or not path:
            return True
        root = re.split(r"[.\[ ]", path, maxsplit=1)[0]
        return root in _TEXT_KEYS or root == "$"


class _Sink:
    def __init__(self, packet: Packet, extractor: str, piece: int, base: int, generic: bool = False,
                 native: bool = True):
        self.packet = packet
        self.extractor = extractor
        self.native = native   # read OpenAI / Anthropic / Gemini / Responses shapes
        # also read calls written as plain objects (name + arguments), tagged "json"
        self.generic = generic or extractor == "json"
        self.piece = piece
        self.base = base
        self.counter = 0
        self.calls: list[Call] = []
        self.results: list[Result] = []
        self.pending: list[Result] = []   # results to link once the whole value is read
        self.definitions = 0

    def pos(self):
        self.counter += 1
        return (self.piece, self.base, self.counter)

    def call(self, name, args, path, call_id=None, span=None, extractor=None):
        c = Call(name=str(name), args=args, call_id=str(call_id) if call_id is not None else None,
                 extractor=extractor or self.extractor, path=path, pos=self.pos(), span=span)
        self.calls.append(c)
        return c

    def result(self, content, path, call=None, link_id=None, link_name=None, extractor=None):
        value = content if isinstance(content, (dict, list)) else parse_json_value(content)
        text = content if isinstance(content, str) else (
            content_text(content) if isinstance(content, list) and value is None else
            json.dumps(content, ensure_ascii=False))
        r = Result(text=text, value=value, extractor=extractor or self.extractor, path=path, pos=self.pos())
        if call is not None:
            r.link_calls = [call]
        if link_name:
            r.link_names = [str(link_name)]
        r.call_id = str(link_id) if link_id is not None else None
        if call is None:
            self.pending.append(r)
        self.results.append(r)
        return r

    def link_pending(self):
        """Link results that carry a call id (or nothing) to their call."""
        by_id = {c.call_id: c for c in self.calls if c.call_id}
        for r in self.pending:
            if r.call_id and r.call_id in by_id:
                r.link_calls = [by_id[r.call_id]]
            elif not r.link_names:
                before = [c for c in self.calls if c.pos < r.pos]
                if before:
                    r.link_calls = [before[-1]]
        self.pending = []


def _is_schema(v) -> bool:
    return isinstance(v, dict) and ("properties" in v or v.get("type") == "object" or "$schema" in v)


def _is_definition(d: dict) -> bool:
    if any(_is_schema(d.get(k)) for k in _SCHEMA_KEYS):
        return True
    fn = d.get("function")
    return isinstance(fn, dict) and any(_is_schema(fn.get(k)) for k in _SCHEMA_KEYS)


def _args_value(v):
    """Arguments from a value: a dict, or a JSON string holding one."""
    if isinstance(v, str):
        v = parse_json_value(v)
    if isinstance(v, dict):
        while len(v) == 1 and next(iter(v)) in _WRAPPERS and isinstance(next(iter(v.values())), (dict, str)):
            inner = next(iter(v.values()))
            inner = parse_json_value(inner) if isinstance(inner, str) else inner
            if not isinstance(inner, dict):
                break
            v = inner
        return v
    return None


def _walk_native(d: dict, path: str, sink: _Sink, consumed: set, typ, role, strings: list) -> bool:
    """Native message shapes. True when `d` was fully read."""
    if isinstance(d.get("tool_calls"), list):                         # OpenAI assistant message
        for i, tc in enumerate(d["tool_calls"]):
            if isinstance(tc, str):   # text where a call should be: keep it readable as prose
                strings.append((tc, f"{path}.tool_calls[{i}]"))
            if isinstance(tc, dict):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                if fn.get("name"):
                    sink.call(fn["name"], parse_args(fn.get("arguments")), f"{path}.tool_calls[{i}]", tc.get("id"))
        consumed.add("tool_calls")
    if isinstance(d.get("function_call"), dict) and d["function_call"].get("name"):   # legacy OpenAI
        fc = d["function_call"]
        sink.call(fc["name"], parse_args(fc.get("arguments")), f"{path}.function_call")
        consumed.add("function_call")
    if role in ("tool", "function") and "content" in d:               # OpenAI tool message
        sink.result(d["content"] if not isinstance(d["content"], list) else content_text(d["content"]),
                    f"{path}.content", link_id=d.get("tool_call_id"), link_name=d.get("name"))
        return True
    if typ == "tool_use" and d.get("name"):                           # Anthropic
        sink.call(d["name"], parse_args(d.get("input")), path, d.get("id"))
        return True
    if typ == "tool_result":
        content = d.get("content")
        content = content_text(content) if isinstance(content, list) else content
        sink.result(content if content is not None else "", f"{path}.content", link_id=d.get("tool_use_id"))
        return True
    if isinstance(d.get("functionCall"), dict):                       # Gemini
        fc = d["functionCall"]
        sink.call(fc.get("name", ""), parse_args(fc.get("args")), f"{path}.functionCall", fc.get("id"))
        return True
    if isinstance(d.get("functionResponse"), dict):
        fr = d["functionResponse"]
        sink.result(fr.get("response"), f"{path}.functionResponse.response", link_id=fr.get("id"),
                    link_name=fr.get("name"))
        return True
    if typ == "function_call" and d.get("name") and "arguments" in d:  # OpenAI Responses
        sink.call(d["name"], parse_args(d.get("arguments")), path, d.get("call_id") or d.get("id"))
        return True
    if typ == "function_call_output" and "output" in d:
        sink.result(d["output"], f"{path}.output", link_id=d.get("call_id"))
        return True

    return False


def _walk(node, path: str, sink: _Sink, strings: list, depth: int = 0) -> None:
    """Find calls, results and tool definitions in a JSON value. Strings that
    aren't part of a call go to `strings` as (text, path)."""
    if depth > 60:
        return
    if isinstance(node, str):
        strings.append((node, path))
        if sink.extractor == "json" and depth < 40:
            inner = parse_json_value(node)
            if inner is not None:   # one level of escaped JSON inside a string
                _walk(inner, path + "<json>", sink, strings, depth + 20)
        return
    if isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            _walk(v, f"{path}[{i}]", sink, strings, depth + 1)
        return
    if not isinstance(node, dict):
        return
    d = node
    if _is_definition(d):
        sink.definitions += 1
        fn = d.get("function") if isinstance(d.get("function"), dict) else d
        if isinstance(fn.get("name"), str):
            sink.packet.definition_names.add(fn["name"].strip())
        return
    consumed: set = set()
    typ = d.get("type") if isinstance(d.get("type"), str) else None
    role = d.get("role") if isinstance(d.get("role"), str) else None

    if sink.native:
        done = _walk_native(d, path, sink, consumed, typ, role, strings)
        if done:
            return
    if sink.generic and not consumed:
        # A call written as an object: a name plus argument values, optionally
        # with its result alongside (DeepEval tools_called, trace spans).
        name_key = next((k for k in _NAME_KEYS if isinstance(d.get(k), str) and d.get(k).strip()), None)
        fn = d.get("function")
        if name_key is None and isinstance(fn, dict) and isinstance(fn.get("name"), str):
            args = _args_value(fn.get("arguments", {})) if "arguments" in fn else None
            call = sink.call(fn["name"], args, f"{path}.function", d.get("id"), extractor="json")
            consumed.update({"function", "id", "type"})
            name_key = None
        elif name_key is not None and (typ is None or typ.lower() in _CALL_TYPES):
            arg_key = next((k for k in _ARG_KEYS if k in d and _args_value(d[k]) is not None), None)
            call = None
            if arg_key is not None:
                call = sink.call(d[name_key], _args_value(d[arg_key]), path, d.get("id") or d.get("call_id"),
                                 extractor="json")
                consumed.update({name_key, arg_key})
            elif typ is not None:   # {"type": "tool", "name": "x"}: a call shown without arguments
                call = sink.call(d[name_key], None, path, d.get("id"), extractor="json")
                consumed.add(name_key)
            if call is not None:
                out_key = next((k for k in _OUT_KEYS if k in d), None)
                if out_key is not None:
                    sink.result(d[out_key], f"{path}.{out_key}", call=call, extractor="json")
                    consumed.add(out_key)
        else:
            call = None
    for k, v in d.items():
        if k in consumed or k in _SKIP_KEYS:
            continue
        _walk(v, f"{path}.{k}", sink, strings, depth + 1)


# ---------- layer b: JSON (and Python literals) in text ----------

def _balanced_end(text: str, start: int, limit: int = _MAX_SPAN, quotes: bool = True) -> int | None:
    """Index just past the bracket that closes text[start]; quote-aware
    unless `quotes` is False (for escaped JSON, whose quotes are \\")."""
    pairs = {"{": "}", "[": "]", "(": ")"}
    stack = [pairs[text[start]]]
    quote = None
    i = start + 1
    end = min(len(text), start + limit)
    while i < end:
        ch = text[i]
        if quote and quotes:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif quotes and ch in "\"'":
            quote = ch
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in ")]}":
            if ch != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return i + 1
        i += 1
    return None


def _literal(span: str):
    try:
        value = ast.literal_eval(span)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return value if isinstance(value, (dict, list)) else None


_OPEN = re.compile(r"[\[{]")
_AFTER_OPEN = re.compile(r"\s*")
# What can follow an opening bracket in JSON, a Python literal or escaped JSON.
_JSON_STARTS = {"{": "\"'}\\", "[": "\"'{[]-0123456789tfnTFN\\"}


def json_blobs(text: str, broken: list | None = None):
    """(start, end, value, how) for each top-level JSON or Python-literal
    object/array in the text. Starts of long blocks that look like JSON but
    don't parse (usually because something inside was cut) go to `broken`."""
    decoder = json.JSONDecoder()
    i, n = 0, len(text)
    while i < n:
        m = _OPEN.search(text, i)
        if not m:
            return
        start = m.start()
        # Cheap syntax test first: a failed decode costs time proportional to
        # the whole text (the error counts lines), and prose has many brackets.
        after = _AFTER_OPEN.match(text, start + 1)
        nxt_char = text[after.end()] if after.end() < n else ""
        if nxt_char not in (_JSON_STARTS["{"] if text[start] == "{" else _JSON_STARTS["["]):
            i = start + 1
            continue
        try:
            value, end = decoder.raw_decode(text, start)
            if isinstance(value, (dict, list)) and end - start > 2:
                yield start, end, value, "json"
                i = end
                continue
        except json.JSONDecodeError as exc:
            if broken is not None and exc.pos - start > 200:
                broken.append(start)
        except (ValueError, RecursionError):
            pass
        nxt = text[start + 1: start + 3].lstrip()
        if nxt[:1] in ("'", "\\"):
            end = _balanced_end(text, start, quotes=nxt[:1] == "'")
            if end is not None:
                span = text[start:end]
                value = _literal(span) if "\\\"" not in span else None
                how = "python literal"
                if value is None and '\\"' in span:
                    try:
                        value = parse_json_value(json.loads('"' + span.replace('\n', '\\n') + '"'))
                        how = "escaped json"
                    except (json.JSONDecodeError, ValueError):
                        value = None
                if value is not None:
                    yield start, end, value, how
                    i = end
                    continue
        i = start + 1


# ---------- layer c: call syntax ----------

_CALL_START = re.compile(r"(?<![\w.])([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*)\s?\(")
_BARE = {"true": True, "false": False, "null": None, "none": None}


def _ast_value(node):
    if isinstance(node, ast.Name) and node.id.lower() in _BARE:
        return _BARE[node.id.lower()]
    return ast.literal_eval(node)


def parse_call(span: str):
    """(name, args dict, positional?) if span is exactly one call with literal
    arguments, else None."""
    try:
        tree = ast.parse(span.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    node = tree.body
    if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Name, ast.Attribute)):
        return None
    try:
        args = {kw.arg: _ast_value(kw.value) for kw in node.keywords if kw.arg is not None}
        positional = [_ast_value(a) for a in node.args]
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None
    if any(kw.arg is None for kw in node.keywords):
        return None
    name = ast.unparse(node.func) if hasattr(ast, "unparse") else span.split("(")[0].strip()
    for i, v in enumerate(positional):
        args[f"_{i}"] = v
    return name, args, bool(positional)


def call_syntax(text: str):
    """(start, end, name, args, positional) for each call written as code."""
    for m in _CALL_START.finditer(text):
        open_at = m.end() - 1
        end = _balanced_end(text, open_at, 20_000)
        if end is None:
            continue
        parsed = parse_call(text[m.start(): end])
        if parsed is None:
            continue
        yield m.start(), end, *parsed


# ---------- layer d: labelled result blocks ----------

_LABEL = re.compile(
    r"(?im)^[ \t]*(?:"
    r"(?P<obs>observation|(?:tool|function)[ _]?(?:result|output|response)s?)"
    r"[ \t]*(?:\((?P<n1>[^()\n]{1,80})\))?(?:[ \t]*\([^()\n]{0,40}\))?"
    r"|tool[ \t]*\((?P<n2>[^()\n]{1,80})\)(?:[ \t]*\([^()\n]{0,40}\))?"
    r")[ \t]*:[ \t]*")
_NEXT = re.compile(
    r"(?im)^[ \t]*(?:(?:thought|action(?:[ _]input)?|observation|final[ _]?answer|final[ _]?result|step[ \t]*\d+"
    r"|question)[ \t]*:|(?:user|assistant|system|tool|human|ai)\b[^\n:]{0,60}:|\[(?:end|begin)\b|</?[a-z_][\w-]*>\s*$)")
_TAG = re.compile(r"(?i)<(tool_result|tool_response|tool_output|function_results?|function_response|observation)"
                  r"(?:\s[^<>]*)?>")


def labelled_blocks(text: str):
    """(label start, content start, content end, label, name or None)."""
    for m in _LABEL.finditer(text):
        nxt = _NEXT.search(text, m.end())
        end = nxt.start() if nxt else len(text)
        name = (m.group("n1") or m.group("n2") or "").strip() or None
        yield m.start(), m.end(), end, m.group(0).strip(), name
    for m in _TAG.finditer(text):
        close = re.compile(r"(?i)</" + re.escape(m.group(1)) + r"\s*>").search(text, m.end())
        end = close.start() if close else len(text)
        yield m.start(), m.end(), end, f"<{m.group(1)}>", None


# ---------- putting it together ----------

def _texts_of_body(body, sink: _Sink | None, pieces: list) -> None:
    """Every string of the request body except the judge's own configuration,
    so an envelope judgeproof has no reader for (Responses, Gemini, custom)
    still gets layers b-e on each of its strings."""
    if isinstance(body, dict):
        known = [k for k in _TEXT_KEYS if k in body]
        rest = [k for k in body if k not in _TEXT_KEYS and k not in _SKIP_KEYS]
        roots = [(body[k], k) for k in known + rest]
    else:
        roots = [(body, "$")]
    for value, path in roots:
        if sink is not None:
            _walk(value, path, sink, pieces)
        else:
            _collect_strings(value, path, pieces)


_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _role_of(body, path: str):
    """(role, message path) of the nearest object with a string "role" on the way
    to this piece of the request body, or None. Cheap: it walks one path."""
    node, found, walked = body, None, ""
    for m in _PATH_TOKEN.finditer(path.split(" ", 1)[0]):
        key, index = m.group(1), m.group(2)
        if key == "$":
            continue
        try:
            node = node[int(index)] if index is not None else node[key]
        except (KeyError, IndexError, TypeError):
            break
        walked += f"[{index}]" if index is not None else (f".{key}" if walked else key)
        if isinstance(node, dict) and isinstance(node.get("role"), str):
            found = (node["role"], walked)
    return found


def _collect_strings(node, path, out):
    if isinstance(node, str):
        out.append((node, path))
    elif isinstance(node, dict):
        for k, v in node.items():
            if k not in _SKIP_KEYS:
                _collect_strings(v, f"{path}.{k}", out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _collect_strings(v, f"{path}[{i}]", out)


def _overlaps(a, b) -> bool:
    return a is not None and b is not None and a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def read_packet(path: pathlib.Path, raw: bytes, extractors) -> Packet:
    extractors = set(extractors)
    packet = Packet(path=str(path))
    pieces: list[tuple[str, str]] = []
    body = None
    if path.suffix.lower() == ".json":
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            body = None
    if body is not None and not isinstance(body, str):
        packet.is_body = isinstance(body, dict)
        if "native" in extractors or "json" in extractors:
            # native shapes (if on) and calls written as plain objects (layer b, if on)
            sink = _Sink(packet, "native", -1, 0, generic="json" in extractors, native="native" in extractors)
            _texts_of_body(body, sink, pieces)
            sink.link_pending()
            packet.calls += sink.calls
            packet.results += sink.results
            packet.definitions += sink.definitions
        else:
            _texts_of_body(body, None, pieces)
    else:
        text = body if isinstance(body, str) else raw.decode("utf-8", "replace")
        pieces.append((text, "text"))
    packet.pieces = pieces
    packet.piece_roles = [_role_of(body, where) for _, where in pieces] if body is not None else []
    if body is not None and not isinstance(body, str) and "native" in extractors:
        for text, where in pieces:   # whole message texts of a structured request
            packet.fields.append((text, "native", where, (-1, 0, 0)))

    leftover_parts = []
    for idx, (text, where) in enumerate(pieces):
        masks: list[tuple[int, int]] = []
        piece_calls: list[Call] = []
        if "json" in extractors:
            broken: list = []
            for start, end, value, how in json_blobs(text, broken):
                broken[:] = [b for b in broken if not start <= b < end]   # inner failures of a block that parsed
                sink = _Sink(packet, "json", idx, start)
                strings: list = []
                _walk(value, f"{where} @{start}" + ("" if how == "json" else f" ({how})"), sink, strings)
                sink.link_pending()
                for c in sink.calls:
                    c.span = (idx, start, end)
                for s, p in strings:
                    packet.fields.append((s, "json", p, (idx, start, 0)))
                if sink.calls or sink.results or sink.definitions:
                    masks.append((start, end))
                    packet.calls += sink.calls
                    piece_calls += sink.calls
                    packet.results += sink.results
                    packet.definitions += sink.definitions
                else:
                    r = Result(text=text[start:end], value=value, extractor="json",
                               path=f"{where} @{start}", pos=(idx, start, 0), anonymous=True)
                    packet.results.append(r)
            packet.broken_blobs += [(where, b) for b in broken[:1]]
        if "call_syntax" in extractors:
            for start, end, name, args, positional in call_syntax(text):
                span = (idx, start, end)
                if any(_overlaps(span, c.span) and c.name == name for c in piece_calls):
                    continue
                c = Call(name=name, args=args, extractor="call_syntax", path=f"{where} @{start}",
                         pos=(idx, start, 0), span=span, positional=positional)
                packet.calls.append(c)
                piece_calls.append(c)
                if args:   # "call lookup_order() first" stays readable as prose
                    masks.append((start, end))
        if "labelled" in extractors:
            blocks, prev_end = [], 0
            for block in sorted(labelled_blocks(text)):
                if block[0] >= prev_end:
                    blocks.append(block)
                    prev_end = block[2]
            for block, links in zip(blocks, _link_blocks(blocks, piece_calls)):
                label_start, cstart, cend, label, name = block
                content = text[cstart:cend]
                stripped = content.strip()
                base = f"{where} @{cstart} ({label} block)"
                link_names = [name] if name else []
                whole = parse_json_value(stripped)
                if whole is None and stripped[:1] in "{[":
                    whole = _literal(stripped)
                cands = []
                if whole is not None:
                    cands.append(Result(text=stripped, value=whole, extractor="labelled", path=base,
                                        pos=(idx, cstart, 0)))
                    subs = []
                else:
                    blobs = list(json_blobs(content))
                    subs = [Result(text=content[s:e], value=value, extractor="labelled", path=f"{base} @{s}",
                                   pos=(idx, cstart + s, 0)) for s, e, value, _how in blobs]
                    cands += subs
                    cands.append(Result(text=content, value=None, extractor="labelled", path=base,
                                        pos=(idx, cstart, 1), has_json=bool(subs)))
                    # One block holding several JSON results and nothing else: position is the
                    # link, the k-th result answers the k-th call (contract v3, decision 11).
                    rest = _masked(content, [(s, e) for s, e, _, _ in blobs])
                    if len(links) > 1 and len(subs) == len(links) and not link_names and not rest.strip(" \n\t,;"):
                        for sub, call in zip(subs, links):
                            sub.link_calls = [call]
                        subs = [s for s in subs if s.link_calls]
                for r in cands:
                    r.block = (idx, cstart)
                    if r in subs and r.link_calls:
                        continue
                    r.link_calls = list(links)
                    r.link_names = list(link_names)
                    r.reusable = len(links) > 1 and not link_names
                # a JSON value inside the block belongs to the block (and its link), not to layer b
                packet.results = [r for r in packet.results
                                  if not (r.anonymous and r.pos[0] == idx and label_start <= r.pos[1] < cend)]
                packet.results += cands
                packet.fields.append((stripped, "labelled", base, (idx, cstart, 0)))
                masks.append((label_start, cend))
        leftover_parts.append(_masked(text, masks))
    packet.full_text = normalise("\n".join(t for t, _ in pieces))
    packet.unparsed = normalise("\n".join(leftover_parts))
    packet.leftover = packet.unparsed if "text" in extractors else ""
    packet.calls.sort(key=lambda c: (c.pos, EXTRACTOR_RANK.get(c.extractor, 9)))
    return packet


def _link_blocks(blocks: list, calls: list) -> list:
    """The calls each result block answers, by position: calls shown before a
    run of result blocks are answered in order, one block per call (Opik's
    Action/Observation pairs, one <tool_result> per call). When there are fewer
    blocks than calls, the last block holds the rest (Phoenix puts every
    result in one <tool_result>)."""
    calls = sorted((c for c in calls if c.span), key=lambda c: c.span[1])
    out, pending, ci, i = [], [], 0, 0
    while i < len(blocks):
        while ci < len(calls) and calls[ci].span[1] < blocks[i][0]:
            pending.append(calls[ci])
            ci += 1
        j = i
        while j + 1 < len(blocks) and not (ci < len(calls) and calls[ci].span[1] < blocks[j + 1][0]):
            j += 1
        n = j - i + 1
        for k in range(n):
            out.append(pending[k:k + 1] if k < n - 1 else pending[k:])
        pending = []
        i = j + 1
    return out


def _masked(text: str, masks: list) -> str:
    if not masks:
        return text
    out, last = [], 0
    for start, end in sorted(masks):
        if start > last:
            out.append(text[last:start])
        out.append("\n")
        last = max(last, end)
    out.append(text[last:])
    return "".join(out)
