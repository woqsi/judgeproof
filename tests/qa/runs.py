# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The test suite's own reading of an agent run (OpenAI Chat Completions or
Anthropic Messages). Used to drive mutations and to write answer keys; it is
not judgeproof's reader.

Step numbers follow the 0.1.x convention: the index of the message in the
run's message list (for OpenAI the system message counts; for Anthropic the
top-level `system` does not). The contract does not pin this down, so the
comparator never matches on `step`.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field


@dataclass
class Call:
    index: int  # order of the call in the run, 0-based
    step: int  # message index of the assistant message holding the call
    id: str | None
    name: str
    args: dict
    result: str | None = None  # the tool result as the run stores it (a string)
    result_step: int | None = None

    @property
    def result_json(self):
        """The result parsed as JSON when it is a JSON object or list, else None."""
        if self.result is None:
            return None
        try:
            v = json.loads(self.result)
        except ValueError:
            return None
        return v if isinstance(v, (dict, list)) else None


@dataclass
class Run:
    format: str  # "openai" or "anthropic"
    user: str
    reply: str
    calls: list[Call] = field(default_factory=list)
    call_only_steps: list[int] = field(default_factory=list)  # assistant steps with tool calls and no text
    tools: list[dict] = field(default_factory=list)  # tool definitions, if the run has them
    data: object = None

    def steps(self) -> list[list[Call]]:
        out: dict[int, list[Call]] = {}
        for c in self.calls:
            out.setdefault(c.step, []).append(c)
        return [out[k] for k in sorted(out)]


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return str(content)


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    return json.loads(raw)


def read_run(src) -> Run:
    if isinstance(src, (str, pathlib.Path)):
        data = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))
    else:
        data = src
    messages = data if isinstance(data, list) else data["messages"]
    anthropic = any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result") for b in m["content"])
        for m in messages
    )
    run = Run(format="anthropic" if anthropic else "openai", user="", reply="", data=data)
    if isinstance(data, dict):
        for t in data.get("tools") or []:
            fn = t.get("function", t)
            run.tools.append({"name": fn["name"], "description": fn.get("description", ""),
                              "parameters": fn.get("parameters") or fn.get("input_schema") or {}})
    by_id: dict[str, Call] = {}
    for i, m in enumerate(messages):
        role = m.get("role")
        if anthropic:
            content = m.get("content")
            blocks = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            if role == "user":
                results = [b for b in blocks if b.get("type") == "tool_result"]
                if results:
                    for b in results:
                        c = by_id[b["tool_use_id"]]
                        c.result, c.result_step = _text_of(b.get("content")), i
                elif not run.user:
                    run.user = _text_of(blocks)
            elif role == "assistant":
                uses = [b for b in blocks if b.get("type") == "tool_use"]
                text = _text_of(blocks)
                for b in uses:
                    c = Call(len(run.calls), i, b.get("id"), b["name"], dict(b.get("input") or {}))
                    run.calls.append(c)
                    by_id[c.id] = c
                if uses and not text.strip():
                    run.call_only_steps.append(i)
                if not uses and text:
                    run.reply = text
        else:
            if role == "user" and not run.user:
                run.user = _text_of(m.get("content"))
            elif role == "assistant":
                tcs = m.get("tool_calls") or []
                for tc in tcs:
                    fn = tc["function"]
                    c = Call(len(run.calls), i, tc.get("id"), fn["name"], _args(fn.get("arguments")))
                    run.calls.append(c)
                    by_id[c.id] = c
                text = _text_of(m.get("content"))
                if tcs and not text.strip():
                    run.call_only_steps.append(i)
                if not tcs and text:
                    run.reply = text
            elif role == "tool":
                c = by_id[m["tool_call_id"]]
                c.result, c.result_step = _text_of(m.get("content")), i
    return run
