# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The recording fake judge, end to end over HTTP, then fed to `input check`."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from judgeproof.capture import Handler, instance_from_schema

from .conftest import RUN


@pytest.fixture
def server(tmp_path):
    Handler.out_dir = tmp_path / "captures"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", Handler.out_dir
    srv.shutdown()
    srv.server_close()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_records_request_and_returns_parseable_verdict(server):
    base, out = server
    run = json.loads(RUN.read_text())
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": json.dumps(run["messages"])}]}
    resp = post(f"{base}/my-tool/v1/chat/completions", body)
    assert resp["choices"][0]["message"]["content"].startswith("The response is correct")
    files = sorted((out / "my-tool").iterdir())
    assert [f.suffixes[-2] for f in files] == [".meta", ".prompt", ".request"]
    assert json.loads(files[2].read_bytes()) == body


def test_schema_and_function_responses(server):
    base, _ = server
    schema = {"type": "object", "properties": {"verdict": {"enum": ["yes", "no"]}, "score": {"type": "integer"}}}
    resp = post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}})
    assert json.loads(resp["choices"][0]["message"]["content"]) == {"verdict": "yes", "score": 1}
    tools = [{"type": "function", "function": {"name": "grade", "parameters": schema}}]
    resp = post(f"{base}/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "tools": tools})
    call = resp["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "grade" and json.loads(call["arguments"])["verdict"] == "yes"


def test_instance_from_schema_refs():
    schema = {"$defs": {"V": {"type": "boolean"}}, "type": "object", "properties": {"ok": {"$ref": "#/$defs/V"}}}
    assert instance_from_schema(schema) == {"ok": True}


def test_capture_then_check(server, cli):
    base, out = server
    run = json.loads(RUN.read_text())
    post(f"{base}/partial/v1/chat/completions",
         {"messages": [{"role": "user", "content": run["messages"][1]["content"]}]})
    packet = next((out / "partial").glob("*.request.json"))
    code, text, _ = cli("input", "check", "--run", RUN, "--packet", packet)
    assert code == 1 and "[PASS] user message" in text and "[FAIL] final reply" in text
