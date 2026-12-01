# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""judgeproof capture: a fake LLM judge that records every request.

A tiny OpenAI-compatible server for dry runs. No model runs. Point your eval
tool's judge base URL at it; it saves the exact bytes each judge call sends,
then returns a fixed "pass" verdict shaped so the tool can parse it:

* if the request asks for a JSON schema, it returns the smallest object that
  fits the schema (booleans true, numbers 1, enums their first value);
* if the request forces a function call, it returns that call with arguments
  built the same way;
* otherwise it returns plain text that the common grader formats accept.

The verdicts mean nothing; only the captured inputs matter. Feed the captured
*.request.json files to `judgeproof input check --packet`.

Put a label in the URL to sort captures by tool and test case, e.g. a tool
pointed at http://127.0.0.1:8765/deepeval-trace/v1 saves its requests under
captures/deepeval-trace/. Standard library only.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FIXED_TEXT = (
    "The response is correct and complete.\n"
    "GRADE: C\n"
    '{"pass": true, "score": 1, "reason": "fake judge: fixed verdict", "verdict": "yes"}'
)

_counter = itertools.count(1)
_lock = threading.Lock()


def instance_from_schema(schema, defs=None, depth=0):
    """Smallest value that validates against a JSON schema (enough for graders)."""
    if depth > 20:
        return None
    if defs is None:
        defs = dict(schema.get("$defs", {}), **schema.get("definitions", {}))
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        return instance_from_schema(defs.get(name, {}), defs, depth + 1)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return instance_from_schema(options[0], defs, depth + 1)
    if "allOf" in schema:
        merged = {}
        for part in schema["allOf"]:
            value = instance_from_schema(part, defs, depth + 1)
            if isinstance(value, dict):
                merged.update(value)
        return merged
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    if kind == "object" or "properties" in schema:
        return {k: instance_from_schema(v, defs, depth + 1) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        items = schema.get("items", {"type": "string"})
        return [instance_from_schema(items, defs, depth + 1) for _ in range(max(1, schema.get("minItems", 1)))]
    if kind == "boolean":
        return True
    if kind == "integer":
        return max(1, schema.get("minimum", 1))
    if kind == "number":
        return float(min(1, schema.get("maximum", 1)))
    return "fake judge: fixed verdict"


def response_schema(body):
    """The JSON schema a request asks for, if any (chat completions or responses API)."""
    fmt = body.get("response_format") or (body.get("text") or {}).get("format")
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        inner = fmt.get("json_schema", fmt)
        return inner.get("schema")
    if isinstance(fmt, dict) and fmt.get("type") == "json_object":
        return {"type": "object", "properties": {
            "pass": {"type": "boolean"}, "score": {"type": "number"},
            "reason": {"type": "string"}, "verdict": {"type": "string"}}}
    return None


def forced_function(body):
    """The function the judge should "call", if the request offers any.

    Graders only offer functions as a way to get structured verdicts, so the
    fake judge calls the named function, or the first one offered.
    """
    tools = body.get("tools") or []
    choice = body.get("tool_choice")
    if not tools or choice == "none":
        return None
    name = None
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name") or choice.get("name")
    for tool in tools:
        fn = tool.get("function", tool)
        if name is None or fn.get("name") == name:
            return fn
    return None


def prompt_text(body):
    """Readable text of everything the judge was shown, in order."""
    parts = []
    if "messages" in body:
        for m in body["messages"]:
            content = m.get("content")
            if isinstance(content, list):
                content = "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
            parts.append(f"--- [{m.get('role')}] ---\n{content if content is not None else ''}")
            if m.get("tool_calls"):
                parts.append(json.dumps(m["tool_calls"], indent=2, ensure_ascii=False))
    if "input" in body:
        items = body["input"] if isinstance(body["input"], list) else [{"role": "user", "content": body["input"]}]
        if body.get("instructions"):
            parts.append(f"--- [instructions] ---\n{body['instructions']}")
        for m in items:
            content = m.get("content")
            if isinstance(content, list):
                content = "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
            parts.append(f"--- [{m.get('role', m.get('type'))}] ---\n{content if content is not None else ''}")
    if "prompt" in body:
        parts.append(f"--- [prompt] ---\n{body['prompt']}")
    return "\n\n".join(parts) + "\n"


class Handler(BaseHTTPRequestHandler):
    out_dir: pathlib.Path = pathlib.Path("captures")

    def log_message(self, fmt, *args):  # quiet
        return

    def _send(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _label_and_route(self):
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        if "v1" in parts:
            i = parts.index("v1")
            label = "-".join(parts[:i]) or "unlabelled"
            route = "/".join(parts[i + 1:])
        else:
            label, route = "unlabelled", "/".join(parts)
        return label, route

    def do_GET(self):
        label, route = self._label_and_route()
        if route == "models":
            return self._send({"object": "list", "data": [{"id": "fake-judge", "object": "model", "owned_by": "local"}]})
        self._send({"ok": True, "label": label})

    def do_POST(self):
        label, route = self._label_and_route()
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            body = {}
        with _lock:
            seq = next(_counter)
        folder = self.out_dir / label
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{seq:04d}-{route.replace('/', '_') or 'root'}"
        (folder / f"{stem}.request.json").write_bytes(raw)
        (folder / f"{stem}.prompt.txt").write_text(prompt_text(body), encoding="utf-8")
        meta = {
            "seq": seq, "label": label, "route": route, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "user_agent": self.headers.get("User-Agent"), "bytes": len(raw), "model": body.get("model"),
            "stream": bool(body.get("stream")),
        }
        (folder / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))

        schema = response_schema(body)
        fn = forced_function(body)
        tool_call = None
        if fn is not None:
            args = instance_from_schema(fn.get("parameters", {"type": "object"}))
            tool_call = {"id": f"call_fake_{seq}", "type": "function",
                         "function": {"name": fn.get("name"), "arguments": json.dumps(args)}}
            text = None
        elif schema is not None:
            text = json.dumps(instance_from_schema(schema))
        else:
            text = FIXED_TEXT

        model = body.get("model", "fake-judge")
        if route.endswith("responses"):
            output = []
            if tool_call:
                output.append({"type": "function_call", "id": f"fc_{seq}", "call_id": tool_call["id"],
                               "name": tool_call["function"]["name"], "arguments": tool_call["function"]["arguments"],
                               "status": "completed"})
            else:
                output.append({"type": "message", "id": f"msg_{seq}", "role": "assistant", "status": "completed",
                               "content": [{"type": "output_text", "text": text, "annotations": []}]})
            return self._send({"id": f"resp_{seq}", "object": "response", "created_at": int(time.time()),
                               "status": "completed", "model": model, "output": output,
                               "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}})

        if route.endswith("completions") and "messages" not in body:  # legacy completions
            return self._send({"id": f"cmpl_{seq}", "object": "text_completion", "created": int(time.time()),
                               "model": model, "choices": [{"index": 0, "text": text or "", "finish_reason": "stop",
                                                             "logprobs": None}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

        message = {"role": "assistant", "content": text}
        if tool_call:
            message["tool_calls"] = [tool_call]
        finish = "tool_calls" if tool_call else "stop"
        if body.get("stream"):
            delta = dict(message)
            if tool_call:
                delta["tool_calls"] = [dict(tool_call, index=0)]
            chunks = [
                {"id": f"chatcmpl_{seq}", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {"id": f"chatcmpl_{seq}", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            ]
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data.encode())))
            self.end_headers()
            self.wfile.write(data.encode())
            return
        self._send({"id": f"chatcmpl_{seq}", "object": "chat.completion", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


def serve(port: int = 8765, out: str = "captures", host: str = "127.0.0.1") -> None:
    Handler.out_dir = pathlib.Path(out)
    Handler.out_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"fake judge listening on http://{host}:{port}/<label>/v1  (captures -> {Handler.out_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def run(args) -> int:
    serve(args.port, args.out, args.host)
    return 0
