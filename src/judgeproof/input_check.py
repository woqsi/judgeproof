# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""judgeproof input: does your LLM judge see what the evaluation needs?

A small, standard-library-only check for agent-eval pipelines, built on the four
input-assurance obligations in Xia et al., "Does the Judge See What the
Evaluation Requires? Input Assurance for LLM Agent Evaluation" (arXiv 2611.02676):

  1. Required content survives rendering.      -> `check` searches the judge's
     input for every tool name, argument, tool result, user message and final
     reply in the agent run, and flags agent steps that reach the judge blank.
  2. Checkers cover their requirements.          -> `check --spec` fails if a
     judging criterion needs a part of the run that no enabled check covers.
  3. A failed check blocks later use.            -> `check` exits non-zero on any
     failure, so a CI step can stop before the judge runs (or its score is used).
  4. The judge reads the same bytes last checked. -> `check --manifest` records a
     SHA-256 of every checked packet; `verify` compares the bytes the judge
     actually received against it.

Inputs
  --run      the agent run as OpenAI-style chat messages: a JSON list of messages,
             or an object with a "messages" list (system/user/assistant/tool roles,
             assistant "tool_calls"). Most agent frameworks can export this.
  --packet   what the judge received. Either a captured OpenAI-compatible request
             body (.json, e.g. from `judgeproof capture` in a dry run), or the
             rendered prompt as plain text (.txt). Pass several if your judge makes
             several calls; content found in any of them counts.

Examples
  judgeproof input check --run run.json --packet judge_request.json
  judgeproof input check --run run.json --packet p1.json --packet p2.json \
      --spec spec.json --manifest checked.json
  judgeproof input verify --manifest checked.json --packet sent.json

Spec file (optional, for obligation 2), JSON:
  {"criteria": [{"id": "credit-promise-matches-policy", "needs": ["results", "reply"]}],
   "checks": ["names", "args", "results", "reply", "user"]}

Exit codes: 0 all checks passed, 1 a check failed, 2 bad input.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

PARTS = ("user", "names", "args", "results", "reply")


# ---------- reading inputs ----------

def load_run(path: pathlib.Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    messages = data.get("messages") if isinstance(data, dict) else data
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError(f"{path}: expected a list of chat messages or an object with 'messages'")
    return messages


_SKIP_KEYS = ("model", "temperature", "seed", "stream", "n", "top_p", "max_tokens", "response_format",
              "tools", "tool_choice")
# Keyed copies are added for scalars up to this length; longer strings are
# prompt text, kept as text only.
_KEYED_MAX = 300


def _strings(node, out: list[str], key=None) -> None:
    """Flatten a JSON request body into text the checks can search. Every
    string is kept as text, and each scalar that sits under a key is also
    written as `"key": value`, so a call sent as an object (Anthropic tool_use
    input, Gemini functionCall args, an object-valued tool result) keeps its
    keys and can be matched by the keyed rules."""
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, str):
        out.append(node)
        if key is not None and len(node) <= _KEYED_MAX:
            out.append(f"{json.dumps(key)}: {json.dumps(node, ensure_ascii=False)}")
    elif isinstance(node, (int, float)):
        out.append(f"{json.dumps(key)}: {node}" if key is not None else str(node))
    elif isinstance(node, dict):
        for k, value in node.items():
            if k in _SKIP_KEYS:
                continue
            _strings(value, out, str(k))
    elif isinstance(node, list):
        for value in node:
            _strings(value, out, key)


def packet_text(raw: bytes, path: pathlib.Path) -> str:
    """Everything a judge was shown, as text. JSON request bodies are decoded."""
    if path.suffix.lower() == ".json":
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            return raw.decode("utf-8", "replace")
        pieces: list[str] = []
        if isinstance(body, dict):
            for key in ("messages", "input", "instructions", "prompt", "system", "contents"):
                if key in body:
                    _strings(body[key], pieces)
        else:
            _strings(body, pieces)
        return "\n".join(pieces)
    return raw.decode("utf-8", "replace")


def normalise(text: str) -> str:
    """Undo one level of JSON escaping and collapse whitespace, so formatting
    differences (indentation, embedded json.dumps output) don't hide content."""
    text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t").replace("\\\\", "\\")
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- what the run requires ----------

def _leaves(value) -> list[str]:
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in _leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in _leaves(v)]
    if value is None or isinstance(value, bool):
        return []
    return [str(value)]


def _content_text(content) -> str:
    if isinstance(content, list):
        return "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return content or ""


def required_items(messages: list[dict]) -> list[dict]:
    """Each item: part, label, and the strings that must appear (all of them)."""
    items = []
    last_assistant_text = None
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "user":
            text = _content_text(m.get("content"))
            if text.strip():
                items.append({"part": "user", "step": i, "label": f"user message (step {i})", "needles": [text]})
        elif role == "assistant":
            text = _content_text(m.get("content"))
            if text.strip():
                last_assistant_text = (i, text)
            for call in m.get("tool_calls") or []:
                fn = call.get("function", call)
                name = fn.get("name", "")
                keyed = _call_args(fn)
                items.append({"part": "names", "step": i, "label": f"tool name {name!r} (step {i})",
                              "needles": [name], "call": (name, keyed)})
                if keyed:
                    items.append({"part": "args", "step": i, "label": f"arguments of {name!r} (step {i})",
                                  "needles": [v for _, v in keyed], "keyed": keyed})
        elif role == "tool":
            text = _content_text(m.get("content"))
            if text.strip():
                name = m.get("name") or m.get("tool_call_id") or "tool"
                items.append({"part": "results", "step": i, "label": f"result of {name!r} (step {i})",
                              "needles": [text], "fractional": True})
    if last_assistant_text:
        i, text = last_assistant_text
        items.append({"part": "reply", "step": i, "label": f"final reply (step {i})", "needles": [text]})
    return items


# What renderers put between a key and its value: JSON, Python repr, YAML,
# key=value, Markdown tables, XML tags.
_KEY_VALUE_GAP = r"[\s\"'`:=|,<>/\[\]{}()\-]{1,12}"
# Values shorter than this, matched on their own, would turn up by accident.
_MIN_LONE_VALUE = 3


def _keyed_leaves(value, key=None):
    """(key, text) for every scalar leaf. The key is the dict key that holds
    the leaf; None for items of a list (and for a bare top-level value)."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _keyed_leaves(v, str(k))
    elif isinstance(value, list):
        for v in value:
            yield from _keyed_leaves(v, None)
    elif value is not None and not isinstance(value, bool):
        yield key, str(value)


def _bounded(text: str) -> str:
    """Regex for text that does not start or end inside a longer word or number."""
    pattern = re.escape(text)
    if re.match(r"\w", text):
        pattern = r"(?<!\w)" + pattern
    if re.search(r"\w$", text):
        pattern += r"(?!\w)"
    return pattern


def _found(key, value: str, haystack: str) -> bool:
    if key is None:
        return value in haystack
    pattern = _bounded(normalise(key)) + _KEY_VALUE_GAP + _bounded(value)
    return re.search(pattern, haystack) is not None


def _call_args(fn: dict) -> list:
    """(key, value) pairs of a tool call's arguments, normalised. Values shorter
    than 3 characters ("1", "en") are skipped: renderers format them too
    differently to check reliably."""
    raw = fn.get("arguments", {})
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        args = raw
    pairs = [(k, normalise(v)) for k, v in _keyed_leaves(args)]
    return [(k, v) for k, v in pairs if len(v) >= _MIN_LONE_VALUE]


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
        r"<" + k + r"(?:\s[^>]*)?>\s*" + named,                 # <tool>x</tool>, <name>x
    ]


_CALL_WINDOW = 400


# A tool *definition* (a list of available tools) puts the name next to a
# parameter schema; a tool *call* does not. Definitions don't count as calls.
_SCHEMA_NEAR = re.compile(r"(?<![\w.])(?:parameters|properties|input_schema|inputSchema)(?![\w.])")
_SCHEMA_WINDOW = 300


def _call_seen(name: str, args: list, haystack: str) -> bool:
    """True if the judge input shows this call. Any of:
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
    named = _bounded(nm)
    for pattern in _structured_name_patterns(named):
        for m in re.finditer("(?i)" + pattern, haystack):
            if not _SCHEMA_NEAR.search(haystack, m.end(), m.end() + _SCHEMA_WINDOW):
                return True
    for m in re.finditer(named + r"\s*\(", haystack):
        if not args:
            return True
        if any(_found(k, v, haystack[m.end(): m.end() + _CALL_WINDOW]) for k, v in args):
            return True
    if args:
        for m in re.finditer(named, haystack):
            window = haystack[max(0, m.start() - _CALL_WINDOW): m.end() + _CALL_WINDOW]
            if any(_found(k, v, window) for k, v in args):
                return True
    return False


def coverage(needle: str, haystack: str) -> float:
    """Share of the needle's characters found in the judge input, measured
    line by line (JSON values leaf by leaf) so long tool results that were cut
    short score below 1.0 instead of simply failing.

    A JSON value only counts where it appears next to its own key, so a short
    value such as 45 or an order id that the judge saw elsewhere (in the user
    message, the reply or its own instructions) does not count as the tool
    result. Lone values (list items, plain-text lines) shorter than 3
    characters are not checked."""
    norm = normalise(needle)
    if not norm:
        return 1.0
    if norm in haystack:
        return 1.0
    try:
        units = [(k, normalise(v)) for k, v in _keyed_leaves(json.loads(needle))]
    except (json.JSONDecodeError, TypeError):
        units = [(None, normalise(line)) for line in needle.splitlines()]
    units = [(k, v) for k, v in units if v and (k is not None or len(v) >= _MIN_LONE_VALUE)]
    if not units:
        return 0.0
    total = sum(len(v) for _, v in units)
    return sum(len(v) for k, v in units if _found(k, v, haystack)) / total


def blank_steps(messages: list[dict], haystack: str) -> list[str]:
    """Assistant steps whose only content is a tool call that did not reach the
    judge: the 'blank step' failure the paper found (53 of 60 steps)."""
    found = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant" or _content_text(m.get("content")).strip():
            continue
        calls = m.get("tool_calls") or []
        if calls and not any(_call_seen(c.get("function", c).get("name", ""), _call_args(c.get("function", c)), haystack)
                             for c in calls):
            found.append(f"step {i}: assistant step with only tool calls reached the judge with none of them")
    return found


# ---------- commands ----------

def cmd_check(args) -> int:
    try:
        messages = load_run(pathlib.Path(args.run))
        packets = [(pathlib.Path(p), pathlib.Path(p).read_bytes()) for p in args.packet]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    enabled = set(args.require.split(",")) if args.require else set(PARTS)
    unknown = enabled - set(PARTS)
    if unknown:
        print(f"error: unknown parts in --require: {sorted(unknown)} (choose from {PARTS})", file=sys.stderr)
        return 2
    haystack = normalise("\n".join(packet_text(raw, path) for path, raw in packets))

    failures: list[str] = []
    print(f"Obligation 1: required content survives rendering ({len(packets)} judge packet(s))")
    for item in required_items(messages):
        if item["part"] not in enabled:
            continue
        if "call" in item:
            scores = [1.0 if _call_seen(*item["call"], haystack) else 0.0]
        elif "keyed" in item:
            scores = [1.0 if _found(k, v, haystack) else 0.0 for k, v in item["keyed"]]
        else:
            scores = [coverage(n, haystack) for n in item["needles"]]
        if item.get("fractional"):
            score = scores[0]
            ok = score >= args.min_result_coverage
            detail = "all" if score == 1.0 else f"{score:.0%} of it"
        else:
            missing = [n for n, s in zip(item["needles"], scores) if s < 1.0]
            ok = not missing
            detail = "present" if ok else "missing: " + ", ".join(repr(m[:60]) for m in missing[:5])
        print(f"  [{'PASS' if ok else 'FAIL'}] {item['label']}: {detail}")
        if not ok:
            failures.append(item["label"])
    for blank in blank_steps(messages, haystack):
        print(f"  [FAIL] blank step: {blank}")
        failures.append(blank)

    if args.spec:
        print("Obligation 2: checks cover what each judging criterion needs")
        try:
            spec = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: spec: {exc}", file=sys.stderr)
            return 2
        spec_checks = set(spec.get("checks", sorted(enabled)))
        for criterion in spec.get("criteria", []):
            needs = set(criterion.get("needs", []))
            uncovered = sorted(needs - (spec_checks & enabled))
            ok = not uncovered
            print(f"  [{'PASS' if ok else 'FAIL'}] criterion {criterion.get('id')!r} needs {sorted(needs)}"
                  + ("" if ok else f"; no enabled check covers {uncovered}"))
            if not ok:
                failures.append(f"criterion {criterion.get('id')} uncovered")

    if args.manifest:
        manifest = {
            "tool": "judgeproof input check",
            "passed": not failures,
            "run_sha256": hashlib.sha256(pathlib.Path(args.run).read_bytes()).hexdigest(),
            "packets": [{"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                        for path, raw in packets],
        }
        pathlib.Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Obligation 4: wrote SHA-256 of {len(packets)} checked packet(s) to {args.manifest}")

    print("Obligation 3: a failed check blocks later use")
    if failures:
        print(f"  BLOCK: {len(failures)} check(s) failed; exit 1 so the pipeline stops before using the judge")
        return 1
    print("  OK: all checks passed")
    return 0


def cmd_verify(args) -> int:
    try:
        manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
        sent = [(p, pathlib.Path(p).read_bytes()) for p in args.packet]
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Obligation 4: the judge reads the same bytes last checked")
    if not manifest.get("passed"):
        print("  [FAIL] the manifest records a failed check; these packets must not be used")
        return 1
    checked = {p["sha256"] for p in manifest.get("packets", [])}
    bad = 0
    for path, raw in sent:
        digest = hashlib.sha256(raw).hexdigest()
        ok = digest in checked
        bad += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {path}: sha256 {digest[:16]}... "
              + ("matches a checked packet" if ok else "was never checked (changed after checking?)"))
    return 1 if bad else 0
