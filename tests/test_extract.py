# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Judge-request extractors, layer by layer (0.2.0)."""
import json
import pathlib

import pytest

from judgeproof.events import EXTRACTORS
from judgeproof.extract import call_syntax, json_blobs, labelled_blocks, parse_call, read_packet

from .conftest import packets


def _read(tmp_path, content, suffix=".txt", extractors=EXTRACTORS):
    path = tmp_path / f"p{suffix}"
    raw = (json.dumps(content) if suffix == ".json" else content).encode()
    path.write_bytes(raw)
    return read_packet(pathlib.Path(path), raw, extractors)


def _calls(packet):
    return [(c.name, c.args, c.extractor) for c in packet.calls]


# ---- a. native ----

def test_native_openai_tool_calls(tmp_path):
    body = {"model": "m", "messages": [
        {"role": "user", "content": "grade this"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "A1"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "held"}'}],
        "tools": [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]}
    p = _read(tmp_path, body, ".json")
    assert _calls(p) == [("lookup_order", {"order_id": "A1"}, "native")]
    (r,) = [r for r in p.results if not r.anonymous]
    assert r.extractor == "native" and r.value == {"status": "held"} and r.link_calls == [p.calls[0]]
    assert ("grade this", "messages[0].content") in p.pieces


def test_native_anthropic_and_gemini(tmp_path):
    body = {"messages": [{"role": "user", "content": [
        {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": 1}},
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "ok"}]}]}]}
    p = _read(tmp_path, body, ".json")
    assert _calls(p) == [("f", {"x": 1}, "native")]
    assert p.results[0].text == "ok" and p.results[0].link_calls == [p.calls[0]]
    body = {"contents": [{"role": "model", "parts": [{"functionCall": {"name": "g", "args": {"y": "2"}}}]},
                         {"role": "user", "parts": [{"functionResponse": {"name": "g", "response": {"z": 3}}}]}]}
    p = _read(tmp_path, body, ".json")
    assert _calls(p) == [("g", {"y": "2"}, "native")]
    assert p.results[0].value == {"z": 3} and p.results[0].link_names == ["g"]


def test_native_layer_can_be_turned_off(tmp_path):
    body = {"messages": [{"role": "assistant", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": '{"a": "bcd"}'}}]}]}
    # layer b still reads a call written as an object, and says so
    assert _calls(_read(tmp_path, body, ".json", extractors=("json", "text"))) == [("f", {"a": "bcd"}, "json")]
    assert _read(tmp_path, body, ".json", extractors=("call_syntax", "text")).calls == []


def test_responses_items_and_untrusted_fields(tmp_path):
    body = {"model": "o5", "input": [
        {"type": "function_call", "name": "f", "arguments": '{"a": "bcd"}', "call_id": "x"},
        {"type": "function_call_output", "call_id": "x", "output": "done"}],
        "metadata": {"note": "x"}, "reference": {"text": "the answer"}}
    p = _read(tmp_path, body, ".json")
    assert [(c.name, c.args) for c in p.calls] == [("f", {"a": "bcd"})]
    assert p.results[0].link_calls == [p.calls[0]]
    assert p.trusted("input[0]") and not p.trusted("reference.text")
    assert "x" not in [t for t, _ in p.pieces]   # metadata is configuration, never read


# ---- b. JSON in text ----

def test_json_blobs_finds_objects_and_python_reprs():
    text = 'x {"a": 1} y [1, 2, 3] z {\'b\': True} w {\\"c\\": \\"d\\"} [BEGIN TASK (x)]'
    found = [(v, how) for _, _, v, how in json_blobs(text)]
    assert found == [({"a": 1}, "json"), ([1, 2, 3], "json"), ({"b": True}, "python literal"),
                     ({"c": "d"}, "escaped json")]


def test_deepeval_tools_called_are_calls_with_results(tmp_path):
    text = 'tools called:\n[{"name": "lookup_order", "type": "FUNCTION", "output": {"status": "held"},' \
           ' "input_parameters": {"order_id": "A1"}}]'
    p = _read(tmp_path, text)
    assert _calls(p) == [("lookup_order", {"order_id": "A1"}, "json")]
    (r,) = p.results
    assert r.value == {"status": "held"} and r.link_calls == [p.calls[0]]
    assert "A1" not in p.leftover   # the parsed blob is not searched again as text


def test_openai_messages_pasted_as_json_with_escaped_arguments(tmp_path):
    msgs = [{"role": "assistant", "tool_calls": [{"id": "c9", "type": "function", "function": {
        "name": "f", "arguments": json.dumps({"q": "late delivery"})}}]},
        {"role": "tool", "tool_call_id": "c9", "content": json.dumps({"n": 45})}]
    p = _read(tmp_path, "<solution>\n" + json.dumps({"messages": msgs}, indent=2) + "\n</solution>")
    assert _calls(p) == [("f", {"q": "late delivery"}, "json")]
    assert p.results[0].value == {"n": 45} and p.results[0].link_calls == [p.calls[0]]


def test_one_level_of_escaped_json_inside_a_string(tmp_path):
    inner = json.dumps({"status": "held", "eta": "2026-11-18"})
    text = json.dumps({"name": "lookup_order", "input": json.dumps({"inputParameters": {"order_id": "A1"}}),
                       "output": inner, "type": "tool"})
    p = _read(tmp_path, text)
    assert _calls(p) == [("lookup_order", {"order_id": "A1"}, "json")]
    assert p.results[0].value == {"status": "held", "eta": "2026-11-18"}


@pytest.mark.parametrize("definition", [
    {"name": "lookup_order", "description": "d", "parameters": {"type": "object", "properties": {"id": {}}}},
    {"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object", "properties": {}}}},
    {"name": "lookup_order", "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}}},
])
def test_a_tool_definition_is_not_a_call(tmp_path, definition):
    p = _read(tmp_path, "Available tools: " + json.dumps([definition]))
    assert p.calls == [] and p.definitions == 1


def test_name_only_step_is_a_call_without_arguments(tmp_path):
    p = _read(tmp_path, '{"steps": [{"type": "tool", "name": "lookup_order"}, {"type": "span", "name": "chat"}]}')
    assert _calls(p) == [("lookup_order", None, "json")]


# ---- c. call syntax ----

def test_parse_call():
    assert parse_call("lookup_order(order_id='HP-1', n=2, ok=true)") == (
        "lookup_order", {"order_id": "HP-1", "n": 2, "ok": True}, False)
    assert parse_call('f("a", 2)') == ("f", {"_0": "a", "_1": 2}, True)
    assert parse_call("tools.search(q='x')")[0] == "tools.search"
    assert parse_call("lookup_order(order_id)") is None        # not literal arguments: prose, not a call
    assert parse_call("lookup_order (with order_id 4411)") is None
    assert parse_call("f(**kw)") is None


def test_call_syntax_scans_text():
    text = ("Action: lookup_order(order_id=\"HP-48213\", account_id=\"ACCT-90517\")\n"
            "the estimate (see below) and search_help_center(query='late', max_results=1)")
    found = [(n, a) for _, _, n, a, _ in call_syntax(text)]
    assert found == [("lookup_order", {"order_id": "HP-48213", "account_id": "ACCT-90517"}),
                     ("search_help_center", {"query": "late", "max_results": 1})]


# ---- d. labelled blocks ----

def test_labelled_blocks():
    text = ("Step 1:\n  Action: f(a=1)\n  Observation: {\"x\": 1}\n\nStep 2:\n"
            "Tool (lookup_order) (d605): body\nmore body\nAssistant (d605): next\n"
            "<tool_result>\nr1\n\nr2\n</tool_result>")
    blocks = [(text[s:e].strip(), label, name) for _, s, e, label, name in labelled_blocks(text)]
    assert ('{"x": 1}', "Observation:", None) in blocks
    assert ("body\nmore body", "Tool (lookup_order) (d605):", "lookup_order") in blocks
    assert ("r1\n\nr2", "<tool_result>", None) in blocks


def test_labelled_results_link_to_the_calls_they_follow(tmp_path):
    p = _read(tmp_path, "Action: f(a=1)\nObservation: {\"x\": 1}\nAction: g(b=2)\nObservation: plain text here\n")
    obs = [r for r in p.results if r.extractor == "labelled"]
    assert [(r.value, [c.name for c in r.link_calls]) for r in obs] == [({"x": 1}, ["f"]), (None, ["g"])]


def test_inspect_capture_extracts_everything():
    p = read_packet(packets("inspect-history")[0], packets("inspect-history")[0].read_bytes(), EXTRACTORS)
    assert [(c.name, c.extractor) for c in p.calls] == [("lookup_order", "call_syntax"),
                                                        ("search_help_center", "call_syntax")]
    labelled = [r for r in p.results if r.extractor == "labelled"]
    assert [r.link_names for r in labelled] == [["lookup_order"], ["search_help_center"]]


def test_phoenix_tool_result_block_holds_both_results():
    path = packets("phoenix-tool-response")[0]
    p = read_packet(path, path.read_bytes(), EXTRACTORS)
    labelled = [r for r in p.results if r.extractor == "labelled"]
    assert labelled and all(r.reusable and len(r.link_calls) == 2 for r in labelled)
