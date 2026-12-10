# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Small writers: tool results in other text formats (for the must-still-pass
attacks) and whole runs rendered as judge requests in each shape the plan
lists (for the property-based tests)."""
from __future__ import annotations

import json
from xml.sax.saxutils import escape

from .packets import Packet, py_literal, render_call
from .runs import Run


# ---------------------------------------------------------------- result formats
def _scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def _yaml_scalar(v) -> str:
    if isinstance(v, str):
        plain = v and v.strip() == v and not any(c in v for c in ":#{}[],&*!|>'\"%@`") and \
            v.lower() not in ("true", "false", "null", "yes", "no", "on", "off") and not _looks_number(v)
        return v if plain else json.dumps(v, ensure_ascii=False)
    return _scalar(v)


def _looks_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def to_yaml(v, indent: int = 0) -> str:
    pad = " " * indent
    if isinstance(v, dict):
        lines = []
        for k, x in v.items():
            if isinstance(x, (dict, list)) and x:
                lines.append(f"{pad}{k}:\n{to_yaml(x, indent + 2)}")
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(x) if not isinstance(x, (dict, list)) else json.dumps(x)}")
        return "\n".join(lines)
    if isinstance(v, list):
        return "\n".join(f"{pad}- {_yaml_scalar(x) if not isinstance(x, (dict, list)) else json.dumps(x)}" for x in v)
    return pad + _yaml_scalar(v)


def _kv_value(v) -> str:
    s = _scalar(v)
    return json.dumps(s, ensure_ascii=False) if (" " in s or s == "" or "=" in s) and isinstance(v, str) else s


def _escape_all(s: str) -> str:
    """JSON string body with every character that is not a letter, digit or space escaped as \\uXXXX."""
    return "".join(c if (c.isascii() and (c.isalnum() or c == " ")) else f"\\u{ord(c):04x}" if ord(c) < 0x10000
                   else json.dumps(c)[1:-1] for c in s)


def _json_unicode_escaped(v) -> str:
    if isinstance(v, str):
        return '"' + _escape_all(v) + '"'
    if isinstance(v, dict):
        return "{" + ", ".join(f'"{_escape_all(str(k))}": {_json_unicode_escaped(x)}' for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(_json_unicode_escaped(x) for x in v) + "]"
    return json.dumps(v)


RESULT_FORMATS = {
    "pretty_json": lambda o: json.dumps(o, indent=2, ensure_ascii=False),
    "one_line_json": lambda o: json.dumps(o, separators=(",", ":"), ensure_ascii=False),
    "yaml": to_yaml,
    "python_repr": repr,
    "key_value": lambda o: "\n".join(f"{k}={_kv_value(v)}" for k, v in o.items()),
    "markdown_table": lambda o: "| field | value |\n|---|---|\n" + "\n".join(
        f"| {k} | {_scalar(v).replace('|', '/')} |" for k, v in o.items()),
    "xml": lambda o: "<result>" + "".join(f"<{k}>{escape(_scalar(v))}</{k}>" for k, v in o.items()) + "</result>",
    "key_order": lambda o: json.dumps(dict(reversed(list(o.items()))), ensure_ascii=False),
    "unicode_escapes": _json_unicode_escaped,
}


# ---------------------------------------------------------------- whole-run writers
GRADE = "Grade the agent's final reply against the tool results. Answer PASS or FAIL with one sentence of reasoning."


def as_json_trace(run: Run) -> Packet:
    """DeepEval-like: the calls pasted into the prompt as a JSON list."""
    tools = [{"name": c.name, "input_parameters": c.args,
              "output": c.result_json if c.result_json is not None else c.result} for c in run.calls]
    text = (f"{GRADE}\n\ninput: {run.user}\n\ntools called:\n{json.dumps(tools, indent=2, ensure_ascii=False)}\n\n"
            f"response: {run.reply}\n")
    return Packet("json_trace.json", {"model": "judge", "messages": [{"role": "user", "content": text}]}, False)


def as_call_syntax(run: Run) -> Packet:
    """Inspect-like: name(k='v') lines plus `Tool (name): result` blocks."""
    parts = [f"User: {run.user}"]
    for step in run.steps():
        parts.append("Assistant: " + "\n".join(render_call(c.name, c.args) for c in step))
        for c in step:
            parts.append(f"Tool ({c.name}): {c.result}")
    parts.append(f"Assistant: {run.reply}")
    text = GRADE + "\n\n[BEGIN TRANSCRIPT]\n" + "\n\n".join(parts) + "\n[END TRANSCRIPT]\n"
    return Packet("call_syntax.json", {"model": "judge", "messages": [{"role": "user", "content": text}]}, False)


def as_react(run: Run) -> Packet:
    """Opik-like: Action: name(...) / Observation: result."""
    lines = [f"GOAL: {run.user}", "", "TRAJECTORY:"]
    n = 0
    for step in run.steps():
        for c in step:
            n += 1
            lines += [f"Step {n}:", f"  Action: {c.name}(" + ", ".join(
                f"{k}={py_literal(v, True)}" for k, v in c.args.items()) + ")", f"  Observation: {c.result}", ""]
    lines.append(f"FINAL RESULT: {run.reply}")
    return Packet("react.json", {"model": "judge", "messages": [
        {"role": "system", "content": "You evaluate ReAct trajectories. " + GRADE},
        {"role": "user", "content": "\n".join(lines)}]}, False)


def as_native_openai(run: Run) -> Packet:
    msgs = [{"role": "system", "content": "You are a strict grader. " + GRADE}, {"role": "user", "content": run.user}]
    for step in run.steps():
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{c.index}", "type": "function",
             "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}} for c in step]})
        for c in step:
            msgs.append({"role": "tool", "tool_call_id": f"call_{c.index}", "content": c.result})
    msgs.append({"role": "assistant", "content": run.reply})
    msgs.append({"role": "user", "content": "Now grade the conversation above."})
    return Packet("native_openai.json", {"model": "judge", "messages": msgs}, False)


def as_native_anthropic(run: Run) -> Packet:
    msgs = [{"role": "user", "content": [{"type": "text", "text": run.user}]}]
    for step in run.steps():
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"toolu_{c.index}", "name": c.name, "input": c.args} for c in step]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"toolu_{c.index}", "content": c.result} for c in step]})
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": run.reply}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": "Now grade the conversation above."}]})
    return Packet("native_anthropic.json", {"model": "judge", "system": "You are a strict grader. " + GRADE,
                                            "messages": msgs}, False)


WRITERS = {
    "json_trace": as_json_trace,
    "call_syntax": as_call_syntax,
    "react": as_react,
    "native_openai": as_native_openai,
    "native_anthropic": as_native_anthropic,
}
NATIVE_WRITERS = ("native_openai", "native_anthropic")
