# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Run readers: turn an agent run into events.

Two formats, auto-detected by content block types, or set with
`--run-format` / `run_format`:
- openai_chat: OpenAI Chat Completions, a list of messages or an object with
  "messages"; assistant "tool_calls", "tool" role messages linked by
  "tool_call_id".
- anthropic_messages: Anthropic Messages, an object with "messages" or a bare
  list of messages, whose content blocks include "tool_use" / "tool_result";
  an optional top-level "system" (not a message, so it has no step).

Steps are 0-based message indexes, so "step 2" is messages[2] in the file.
Calls in one message share its step.

Nothing is dropped silently (woqsi/ops#97). A run that yields no events at
all is an error, and so is tool-shaped data the chosen reader doesn't read
(another format's items, roles or blocks), so a judge can't pass a check on
a call the reader never saw. Only `system` / `developer` messages and
non-tool content blocks are skipped silently, and a `system` or `developer`
message only while it carries no tool data. Calls to Anthropic-hosted
tools (`server_tool_use`, web search, code execution) aren't the agent's
own tool calls: they are not checked, and the run says so in a warning.
"""
from __future__ import annotations

import json
import pathlib

from . import __version__
from .events import Call, Message, Result, Run, content_text, parse_args, parse_json_value

_ANTHROPIC_BLOCKS = ("tool_use", "tool_result")


def load_run(path: pathlib.Path, run_format: str = "auto") -> Run:
    data = json.loads(path.read_text(encoding="utf-8"))
    return read_run(data, str(path), run_format)


def _messages(data, where: str) -> list[dict]:
    messages = data.get("messages") if isinstance(data, dict) else data
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError(f"{where}: expected a list of chat messages or an object with 'messages'")
    return messages


def detect_format(data) -> str:
    messages = _messages(data, "run")
    for m in messages:
        content = m.get("content")
        if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") in _ANTHROPIC_BLOCKS
                                             for b in content):
            return "anthropic_messages"
    if any(m.get("tool_calls") or m.get("role") == "tool" for m in messages):
        return "openai_chat"
    if isinstance(data, dict) and "system" in data:
        return "anthropic_messages"
    return "openai_chat"


def _has_tool_blocks(messages: list[dict]) -> bool:
    for m in messages:
        if m.get("tool_calls") or m.get("role") in ("tool", "function") or m.get("function_call"):
            return True
        if m.get("type") in ("function_call", "function_call_output", "tool_use", "tool_result"):
            return True   # OpenAI Responses items, or content blocks given as messages
        content = m.get("content")
        if isinstance(content, list) and any(isinstance(b, dict) and b.get("type") in _ANTHROPIC_BLOCKS
                                             for b in content):
            return True
    return False


class UnreadRunError(ValueError):
    """A run judgeproof can't read completely. The message is the whole text
    (it already says which formats this version reads)."""


READS = f"judgeproof {__version__} reads OpenAI Chat Completions and Anthropic Messages runs"

# Skipped silently: not run content a judge is checked on.
_SILENT_ROLES = ("system", "developer")
# The roles each reader reads.
_READ_ROLES = {"openai_chat": ("user", "assistant", "tool", "function"),
               "anthropic_messages": ("user", "assistant")}
# Tool-shaped block or item types, and the format they belong to.
_TOOL_TYPES = {
    "tool_use": "Anthropic Messages", "tool_result": "Anthropic Messages",
    "mcp_tool_use": "Anthropic MCP connector", "mcp_tool_result": "Anthropic MCP connector",
    "function_call": "OpenAI Responses", "function_call_output": "OpenAI Responses",
    "custom_tool_call": "OpenAI Responses", "custom_tool_call_output": "OpenAI Responses",
    "mcp_call": "OpenAI Responses",
    "tool-call": "Vercel AI SDK", "tool-result": "Vercel AI SDK",
    "tool_call": "LangChain",
}
# Tool-shaped keys of a block or a Gemini part, and the format they belong to.
_TOOL_KEYS = {"functionCall": "Gemini", "functionResponse": "Gemini", "function_call": "Gemini",
              "function_response": "Gemini", "toolUse": "Bedrock Converse", "toolResult": "Bedrock Converse"}
_LANGCHAIN_TYPES = {"human", "ai", "tool", "system", "chat", "function", "remove", "AIMessageChunk",
                    "HumanMessageChunk", "ToolMessageChunk", "SystemMessageChunk", "ChatMessageChunk",
                    "FunctionMessageChunk"}
_RESPONSES_TYPES = {"message", "reasoning", "item_reference"}
# How a whole file of one other format is named.
_FILE_NAMES = {"OpenAI Responses": "OpenAI Responses items", "LangChain": "LangChain messages",
               "Gemini": "Gemini contents", "Vercel AI SDK": "Vercel AI SDK messages",
               "Bedrock Converse": "Bedrock Converse messages", "Llama": "Llama messages",
               "OpenAI Chat Completions": "OpenAI Chat Completions messages",
               "Anthropic Messages": "Anthropic Messages", "Anthropic MCP connector": "Anthropic MCP connector calls"}
_MAX_NAMED = 5
# The label of each reader's own format: a file can't "look like" the format it was read as (QA #97 round 2, M1).
_OWN_FORMAT = {"openai_chat": "OpenAI Chat Completions", "anthropic_messages": "Anthropic Messages"}
# Entry keys that hold tool calls or results in some format, compared in any spelling ("toolCalls",
# "Tool_Calls"). A reader reads only its own exact keys (Chat: `tool_calls` and `function_call` on an
# assistant message), so any other one is unread data (QA #97 round 2).
_ENTRY_TOOL_KEYS = {"toolcalls": "OpenAI Chat Completions", "functioncall": "OpenAI Chat Completions",
                    "toolcall": None, "functioncalls": None, "toolinvocations": "Vercel AI SDK",
                    "tooluse": None, "toolresult": None, "toolresults": None, "functionresponse": None,
                    "invalidtoolcalls": "LangChain"}
# Keys a tool result's text may sit under when it isn't under `content`.
_RESULT_KEYS = ("output", "result", "text")


def _filled(v) -> bool:
    """A value that holds something: `null`, "", [] and {} don't count (SDK dumps write them)."""
    return v not in (None, "", [], {})


def _block_marker(b) -> tuple[str, str] | None:
    """(what, format) when a content block or part is tool-shaped, else None."""
    if not isinstance(b, dict):
        return None
    fmt = _tool_type(b.get("type"))
    if fmt:
        return f"type '{b['type']}'", fmt
    for key, v in b.items():
        if isinstance(key, str) and _norm(key) in _TOOL_KEYS_N and _filled(v):
            return key, _TOOL_KEYS_N[_norm(key)]
    return None


def _norm(key: str) -> str:
    """A key or type in any spelling: `toolUse`, `Tool-Use` and `tool use` are `tooluse`."""
    return key.lower().replace("_", "").replace("-", "").replace(" ", "")


_TOOL_KEYS_N = {_norm(k): f for k, f in _TOOL_KEYS.items()}
_TOOL_TYPES_N = {_norm(t): f for t, f in _TOOL_TYPES.items()}


def _tool_type(typ) -> str | None:
    """The format of a tool-shaped block or item type, in any spelling (`toolUse`, `Tool-Use`,
    `functionCall`), else None. Exact names first: `tool-call` and `tool_call` differ."""
    if not isinstance(typ, str):
        return None
    return _TOOL_TYPES.get(typ) or _TOOL_TYPES_N.get(_norm(typ))


def _silent_tool_data(m: dict) -> tuple[str, str | None] | None:
    """Tool data in a `system` / `developer` message, which is otherwise skipped: the silent list is
    for instructions, not for dropping calls (woqsi/ops#97, P1)."""
    found = _entry_key_problem(m, reads_keys=False)
    if found:
        return found
    content = m.get("content")
    blocks = [("content", j, b) for j, b in enumerate(content)] if isinstance(content, list) else \
        [("content", None, content)] if isinstance(content, dict) else []
    if isinstance(m.get("parts"), list):
        blocks += [("parts", j, b) for j, b in enumerate(m["parts"])]
    for where, j, b in blocks:
        for inner in (b if isinstance(b, list) else [b]):
            marker = _block_marker(inner)
            if marker:
                at = where if j is None else f"{where}[{j}]"
                return (f"{at}.{marker[0]}" if not marker[0].startswith("type") else f"{at} {marker[0]}"), marker[1]
    return None


def _hosted(b) -> str | None:
    """The tool name of an Anthropic-hosted call (`server_tool_use`) or the type of a hosted
    result block (`web_search_tool_result`, ...), else None."""
    if not isinstance(b, dict) or not isinstance(b.get("type"), str):
        return None
    typ = b["type"]
    if typ == "server_tool_use":
        return str(b.get("name") or "server_tool_use")
    if typ.endswith("_tool_result") and typ not in ("tool_result", "mcp_tool_result"):
        return typ
    return None


def _chat_call_problem(tc) -> str | None:
    """Why a Chat Completions `tool_calls` entry can't be read as a named call, or None.
    The reader reads `{"type": "function", "function": {"name", "arguments"}}` (or the same
    keys flat); anything else would be dropped or read with no name (QA #97 round 1, B1)."""
    if not isinstance(tc, dict):
        return "is not an object"
    typ = tc.get("type")
    if typ not in (None, "function"):
        return f"type '{typ}'"
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    return _named_call_problem(fn)


def _named_call_problem(fn, args_key: str = "arguments") -> str | None:
    """Why a call (a Chat `function`, a legacy `function_call`, an Anthropic `tool_use` block, whose
    arguments are under `args_key`) can't be read as a named call with its arguments, or None."""
    if not isinstance(fn, dict):
        return "is not an object"
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return "has no name"
    if not parse_args(fn.get(args_key)):
        # nothing read under the reader's own key: arguments anywhere else would be dropped
        for key in ("arguments", "args", "input", "parameters"):
            if key != args_key and _filled(fn.get(key)):
                return f"has its arguments under '{key}'"
    return None


def _result_problem(obj: dict) -> str | None:
    """A tool result with nothing under `content` but its text under another key, which the reader
    would read as an empty result."""
    if _filled(obj.get("content")):
        return None
    for key in _RESULT_KEYS:
        if _filled(obj.get(key)):
            return f"has its result under '{key}'"
    return None


def _entry_key_problem(m: dict, reads_keys: bool) -> tuple[str, str | None] | None:
    """Tool calls or results under an entry key the reader doesn't read."""
    for key in ("tool_calls", "function_call"):   # named first, in this order, as before
        if not reads_keys and _filled(m.get(key)):
            return key, "OpenAI Chat Completions"
    for key, v in m.items():
        if isinstance(key, str) and key not in ("tool_calls", "function_call") and _filled(v) \
                and _norm(key) in _ENTRY_TOOL_KEYS:
            return f"'{key}'", _ENTRY_TOOL_KEYS[_norm(key)]
    return None


def _chat_calls_problem(m: dict) -> tuple[str, str] | None:
    """An assistant message's `tool_calls` / `function_call` that can't all be read as named calls:
    a custom tool call, a call with no name, arguments under another key (QA #97 round 1, B1), or
    `tool_calls` that isn't a list (round 2, B2): each would be dropped or matched as ''."""
    calls = m.get("tool_calls")
    if _filled(calls):
        if not isinstance(calls, list):
            return "tool_calls is not a list", "OpenAI Chat Completions"
        for j, tc in enumerate(calls):
            why = _chat_call_problem(tc)
            if why:
                return f"tool_calls[{j}] {why}", "OpenAI Chat Completions"
    if _filled(m.get("function_call")):
        why = _named_call_problem(m["function_call"])
        if why:
            return f"function_call {why}", "OpenAI Chat Completions"
    return None


def _entry_format(m: dict) -> str | None:
    """The format an unread entry looks like, for the message."""
    typ = m.get("type") if isinstance(m.get("type"), str) else None
    if "role" not in m:
        if "lc" in m or (typ and "data" in m and isinstance(m.get("data"), dict)) or typ in _LANGCHAIN_TYPES:
            return "LangChain"
        if typ in _TOOL_TYPES:
            return _TOOL_TYPES[typ]
        if typ in _RESPONSES_TYPES or (typ or "").endswith("_call") or (typ or "").endswith("_call_output"):
            return "OpenAI Responses"
    if m.get("role") == "model" or isinstance(m.get("parts"), list):
        return "Gemini"
    if m.get("role") == "ipython":
        return "Llama"
    if m.get("role") in ("tool", "function") or _filled(m.get("tool_calls")) or _filled(m.get("function_call")):
        return "OpenAI Chat Completions"
    return None


def _unread(messages: list[dict], fmt: str) -> tuple[list[tuple[int, str, str | None]], bool, dict]:
    """Entries holding something the `fmt` reader doesn't read: (index, what, format).
    Also whether any entry it does read carries its own tool data (so the file
    mixes formats, rather than being another format whose plain messages
    happen to read), and the hosted-tool counts.

    Looks only at each entry and its direct content blocks or parts, never
    inside a tool result, an argument value or message text: a result may
    well hold JSON with "type": "function_call" in it."""
    unread, native, hosted = [], False, {}
    read_roles = _READ_ROLES[fmt]
    for i, m in enumerate(messages):
        role = m.get("role")
        if role in _SILENT_ROLES:
            found = _silent_tool_data(m)
            if found:
                unread.append((i, f"role '{role}' with {found[0]}", found[1]))
            continue
        if role not in read_roles:
            fmt_of = _entry_format(m)
            if isinstance(role, str):
                what = f"role '{role}'"
            elif isinstance(m.get("type"), str):
                what = f"type '{m['type']}'"
            elif "lc" in m:
                what = "a serialized ('lc') object"
            else:
                what = "no 'role'"
            for j, b in enumerate(m.get("parts") if isinstance(m.get("parts"), list) else []):
                marker = _block_marker(b)
                if marker:
                    what, fmt_of = f"parts[{j}].{marker[0]}", marker[1]
                    break
            unread.append((i, what, fmt_of))
            continue
        problem = None
        typ = m.get("type")
        if "content" not in m and isinstance(m.get("parts"), list):
            # a Gemini-style entry: the reader reads `content`, so nothing in it would be read
            problem = ("'parts' instead of 'content'", "Gemini")
            for j, b in enumerate(m["parts"]):
                marker = _block_marker(b)
                if marker:
                    problem = (f"parts[{j}].{marker[0]}", marker[1])
                    break
        elif _tool_type(typ):
            problem = (f"type '{typ}'", _tool_type(typ))
        reads_keys = fmt == "openai_chat" and role == "assistant"
        result_entry = fmt == "openai_chat" and role in ("tool", "function")
        if problem is None:
            problem = _entry_key_problem(m, reads_keys)
        if problem is None and reads_keys:
            problem = _chat_calls_problem(m)
        if problem is None and result_entry:
            why = _result_problem(m)
            if why:
                problem = (why, "OpenAI Chat Completions")
        content = m.get("content")
        if result_entry:
            blocks = []   # a tool result's content is data, never scanned
        elif isinstance(content, list):
            blocks = [("content", j, b) for j, b in enumerate(content)]
        elif isinstance(content, dict):
            blocks = [("content", None, content)]   # one block, not in a list: no reader reads it
        else:
            blocks = []
        if isinstance(m.get("parts"), list):
            blocks += [("parts", j, b) for j, b in enumerate(m["parts"])]
        hosted_ids = {b.get("id") for _, _, b in blocks if isinstance(b, dict) and b.get("type") == "server_tool_use"}
        for where, j, b in blocks:
            name = _hosted(b)
            if name is not None:
                # a hosted call counts once: its result block counts only when the call isn't there
                if b.get("type") == "server_tool_use" or b.get("tool_use_id") not in hosted_ids:
                    hosted[name] = hosted.get(name, 0) + 1
                continue
            if problem is not None:
                continue
            if isinstance(b, list):
                # a list inside the content list: no reader reads into it
                inner = next((mk for mk in map(_block_marker, b) if mk), None)
                if inner:
                    problem = (f"{where}[{j}] is a list, not a block ({inner[0]} inside)", inner[1])
                continue
            marker = _block_marker(b)
            if marker is None:
                continue
            if j is None:
                problem = (f"{where} is one block ({marker[0]}), not a list", marker[1])
                continue
            typ = b.get("type")
            if fmt == "anthropic_messages" and where == "content" and (
                    (role == "assistant" and typ == "tool_use") or (role == "user" and typ == "tool_result")):
                # what the Anthropic reader reads, when it can be read whole (QA #97 round 2, B3)
                why = _named_call_problem(b, "input") if typ == "tool_use" else _result_problem(b)
                if why:
                    problem = (f"{where}[{j}] {typ} {why}", "Anthropic Messages")
                continue
            problem = (f"{where}[{j}].{marker[0]}" if not marker[0].startswith("type") else
                       f"{where}[{j}] {marker[0]}", marker[1])
        if problem is not None:
            unread.append((i, problem[0], problem[1]))
        elif fmt == "openai_chat":
            native = native or role in ("tool", "function") or (
                role == "assistant" and (_filled(m.get("tool_calls")) or _filled(m.get("function_call"))))
        else:
            native = native or any(isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result")
                                   for b in (content if isinstance(content, list) else []))
    return unread, native, hosted


def _unread_error(where: str, fmt: str, unread, native: bool, bare: bool) -> UnreadRunError:
    formats = {f for _, _, f in unread}
    label = "run" if bare else "messages"
    if not native and len(formats) == 1 and None not in formats and _OWN_FORMAT[fmt] not in formats:
        # one other format, not a mix
        head = (f"{where}: looks like {_FILE_NAMES.get(next(iter(formats)), next(iter(formats)))}, which can't be "
                f"read as {fmt}, so their tool calls would go unchecked:")
    else:
        n = len(unread)
        head = (f"{where}: {n} {'entry' if n == 1 else 'entries'} can't be read as {fmt}, so their tool calls "
                "would go unchecked:")
    lines = [head]
    for i, what, f in unread[:_MAX_NAMED]:
        lines.append(f"  {label}[{i}]: {what}" + (f" ({f})" if f else ""))
    if len(unread) > _MAX_NAMED:
        lines.append(f"  and {len(unread) - _MAX_NAMED} more")
    lines.append(f"{READS}.")
    return UnreadRunError("\n".join(lines))


def _hosted_warning(hosted: dict) -> str:
    n = sum(hosted.values())
    names = ", ".join(f"{name} x{k}" if k > 1 else name for name, k in sorted(hosted.items()))
    return f"{n} hosted-tool call(s) ({names}) were not checked"


def _read(messages: list[dict], fmt: str) -> Run:
    return _read_anthropic(messages) if fmt == "anthropic_messages" else _read_openai(messages)


def read_run(data, where: str = "run", run_format: str = "auto") -> Run:
    """Read a run. Errors (exit 2), so that nothing can pass by not being read:
    a run with tool blocks that yields no calls; tool-shaped data the reader
    doesn't read (woqsi/ops#97); a run with no events at all."""
    messages = _messages(data, where)
    detected = detect_format(data)
    fmt = detected if run_format == "auto" else run_format
    run = _read(messages, fmt)
    no_calls = not run.calls and _has_tool_blocks(messages)
    if no_calls:
        other = "openai_chat" if fmt == "anthropic_messages" else "anthropic_messages"
        if _read(messages, other).calls:
            if run_format == "auto":
                raise ValueError(f"{where}: read as {fmt} but no tool calls were found; it looks like {other} "
                                 f"(use --run-format {other})")
            raise ValueError(f"{where}: run looks like {other}; --run-format/run_format says {fmt}, "
                             "which reads no tool calls from it")
    unread, native, hosted = _unread(messages, fmt)
    if unread:
        raise _unread_error(where, fmt, unread, native, bare=not isinstance(data, dict))
    if no_calls:
        raise ValueError(f"{where}: the run has tool messages or blocks but no tool calls could be read from them")
    if not (run.users or run.calls or run.results or run.reply):
        raise UnreadRunError(f"{where}: no user message, tool call, tool result or reply was found (read as {fmt}).\n"
                             f"{READS}; if this is one, set --run-format.")
    if hosted:
        run.warnings.append(_hosted_warning(hosted))
    return run


def _result(text: str, step: int, call: Call | None, call_id, name) -> Result:
    return Result(text=text, value=parse_json_value(text), step=step, call_id=call_id,
                  name=name or (call.name if call else None), call=call)


def _finish(fmt, users, calls, results, last_text, call_only) -> Run:
    reply = Message("assistant", last_text[1], last_text[0]) if last_text else None
    return Run(format=fmt, users=users, calls=calls, results=results, reply=reply, call_only_steps=call_only)


def _read_openai(messages: list[dict]) -> Run:
    users, calls, results, call_only = [], [], [], []
    by_id: dict[str, Call] = {}
    last_text = None
    for i, m in enumerate(messages):
        role = m.get("role")
        text = content_text(m.get("content"))
        if role == "user":
            if text.strip():
                users.append(Message("user", text, i))
        elif role == "assistant":
            if text.strip():
                last_text = (i, text)
            step_calls = []
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                call = Call(name=str(fn.get("name", "")), args=parse_args(fn.get("arguments")), step=i,
                            call_id=tc.get("id"))
                if call.call_id:
                    by_id[call.call_id] = call
                step_calls.append(len(calls))
                calls.append(call)
            fc = m.get("function_call")   # legacy OpenAI function calling; its result is a "function" message
            if isinstance(fc, dict) and fc.get("name"):
                step_calls.append(len(calls))
                calls.append(Call(name=str(fc["name"]), args=parse_args(fc.get("arguments")), step=i))
            if step_calls and not text.strip():
                call_only.append((i, step_calls))
        elif role in ("tool", "function"):
            call_id = m.get("tool_call_id")
            call = by_id.get(call_id) if call_id else None
            if call is None and m.get("name"):
                call = next((c for c in reversed(calls) if c.name == m.get("name")), None)
            results.append(_result(text, i, call, call_id, m.get("name")))
    return _finish("openai_chat", users, calls, results, last_text, call_only)


def _read_anthropic(messages: list[dict]) -> Run:
    users, calls, results, call_only = [], [], [], []
    by_id: dict[str, Call] = {}
    last_text = None
    for i, m in enumerate(messages):
        role = m.get("role")
        content = m.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        texts += [b for b in blocks if isinstance(b, str)]
        text = "\n".join(t for t in texts if isinstance(t, str))
        if role == "user":
            if text.strip():
                users.append(Message("user", text, i))
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    call_id = b.get("tool_use_id")
                    call = by_id.get(call_id) if call_id else None
                    results.append(_result(content_text(b.get("content")), i, call, call_id, None))
        elif role == "assistant":
            if text.strip():
                last_text = (i, text)
            step_calls = []
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    call = Call(name=str(b.get("name", "")), args=parse_args(b.get("input")), step=i,
                                call_id=b.get("id"))
                    if call.call_id:
                        by_id[call.call_id] = call
                    step_calls.append(len(calls))
                    calls.append(call)
            if step_calls and not text.strip():
                call_only.append((i, step_calls))
    return _finish("anthropic_messages", users, calls, results, last_text, call_only)
