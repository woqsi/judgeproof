# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Nothing in a run is dropped silently (woqsi/ops#97, coordinator decision of 8 Dec 2026).

(a) A run that yields no events is exit 2.
(b') Tool-shaped data the chosen reader doesn't read is exit 2, naming where; so is an entry
     with no role the reader reads. Only system / developer messages and non-tool blocks are
     skipped silently. Entries and their direct blocks / parts are looked at, never what is
     inside a tool result, an argument or message text.
Legacy OpenAI `function_call` is read. Anthropic MCP-connector blocks are exit 2;
Anthropic-hosted tools (server_tool_use, web search, ...) are a warning, not an error."""
import json

import jsonschema
import pytest

import judgeproof
from judgeproof.readers import UnreadRunError, read_run

from .conftest import packets

READS = f"judgeproof {judgeproof.__version__} reads OpenAI Chat Completions and Anthropic Messages runs."
SCHEMA = json.loads((__import__("pathlib").Path(judgeproof.__file__).parent / "report.schema.json").read_text())

USER = {"role": "user", "content": "Where is order HP-48213?"}
REPLY = {"role": "assistant", "content": "It shipped."}
CALL = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "HP-48213"}'}}]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": '{"status": "shipped"}'}
CHAT = [USER, CALL, RESULT, REPLY]


def _err(data, **kw) -> str:
    with pytest.raises(UnreadRunError) as exc:
        read_run(data, "run.json", **kw)
    return str(exc.value)


def _write(tmp_path, data, name="run.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


# ---------- (a) no events ----------

@pytest.mark.parametrize("data", [[], {"messages": []}, [{"role": "system", "content": "You are helpful."}],
                                  [{"role": "developer", "content": "x"}, {"role": "user", "content": "   "}]])
def test_a_run_with_no_events_is_an_error(data):
    msg = _err(data)
    assert msg == ("run.json: no user message, tool call, tool result or reply was found (read as openai_chat).\n"
                   f"{READS[:-1]}; if this is one, set --run-format.")


def test_no_events_names_the_format_it_tried():
    assert "(read as anthropic_messages)" in _err([{"role": "system", "content": "x"}],
                                                   run_format="anthropic_messages")


def test_no_events_exits_2_on_the_command_line(cli, tmp_path):
    code, out, err = cli("input", "check", "--run", _write(tmp_path, []), "--packet", packets("inspect-history")[0])
    assert code == 2 and "no user message, tool call, tool result or reply was found" in err
    assert "OK" not in out
    assert "aren't read yet" not in err    # the message says what this version reads, once


# ---------- (b') other formats ----------

def test_gemini_contents_are_named(cli, tmp_path):
    gem = [{"role": "user", "parts": [{"text": "Where is order HP-48213?"}]},
           {"role": "model", "parts": [{"functionCall": {"name": "lookup_order", "args": {"order_id": "HP-48213"}}}]},
           {"role": "user", "parts": [{"functionResponse": {"name": "lookup_order", "response": {"s": "shipped"}}}]},
           {"role": "model", "parts": [{"text": "It shipped."}]}]
    msg = _err(gem)
    assert msg.splitlines()[0] == ("run.json: looks like Gemini contents, which can't be read as openai_chat, so "
                                   "their tool calls would go unchecked:")
    assert "  run[1]: parts[0].functionCall (Gemini)" in msg
    assert "  run[2]: parts[0].functionResponse (Gemini)" in msg
    assert msg.splitlines()[-1] == READS
    code, out, err = cli("input", "check", "--run", _write(tmp_path, gem), "--packet", packets("inspect-history")[0])
    assert code == 2 and "looks like Gemini contents" in err and "OK" not in out


def test_gemini_snake_case_and_function_role():
    snake = [{"role": "user", "parts": [{"text": "hi"}]},
             {"role": "model", "parts": [{"function_call": {"name": "f", "args": {}}, "text": None}]},
             {"role": "function", "parts": [{"function_response": {"name": "f", "response": {"result": 1}}}]}]
    msg = _err(snake)
    assert "parts[0].function_call (Gemini)" in msg and "parts[0].function_response (Gemini)" in msg


def test_langchain_dump_is_named():
    lc = {"messages": [{"type": "human", "content": "hi", "id": "1"},
                       {"type": "ai", "content": "", "tool_calls": [{"name": "f", "args": {}, "id": "t1"}]},
                       {"type": "tool", "content": "ok", "tool_call_id": "t1", "name": "f"},
                       {"type": "ai", "content": "done"}]}
    msg = _err(lc)
    assert "looks like LangChain messages" in msg
    assert "  messages[1]: type 'ai' (LangChain)" in msg


@pytest.mark.parametrize("entry,named", [
    ({"type": "ai", "data": {"content": "x", "tool_calls": []}}, "type 'ai' (LangChain)"),
    ({"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", "AIMessage"], "kwargs": {}},
     "type 'constructor' (LangChain)"),
    ({"type": "AIMessageChunk", "content": "x"}, "type 'AIMessageChunk' (LangChain)"),
])
def test_langchain_wrappers_are_named(entry, named):
    assert named in _err([USER, entry])


def test_responses_items_alone_read_as_one_format():
    """An Agents SDK `to_input_list()` file: plain messages read, but its calls don't; it isn't a mix."""
    items = [{"role": "user", "content": "Where is order HP-48213?"},
             {"type": "function_call", "name": "lookup_order", "arguments": '{"order_id": "HP-48213"}',
              "call_id": "c1", "id": "fc_1", "status": "completed"},
             {"type": "function_call_output", "call_id": "c1", "output": '{"status": "shipped"}'},
             {"type": "message", "role": "assistant", "id": "m1", "status": "completed",
              "content": [{"type": "output_text", "text": "It shipped.", "annotations": []}]}]
    msg = _err(items)
    assert msg.splitlines()[0].startswith("run.json: looks like OpenAI Responses items, which can't be read as")
    assert "  run[1]: type 'function_call' (OpenAI Responses)" in msg
    assert "  run[2]: type 'function_call_output' (OpenAI Responses)" in msg


@pytest.mark.parametrize("typ", ["custom_tool_call", "custom_tool_call_output", "mcp_call"])
def test_more_responses_item_types(typ):
    assert f"type '{typ}' (OpenAI Responses)" in _err(CHAT + [{"type": typ, "name": "x", "call_id": "z"}])


def test_mixed_chat_and_responses_run(cli, tmp_path):
    """QA's repro: a Chat Completions run plus a Responses call the judge never saw passed with every line [PASS]."""
    mixed = CHAT[:3] + [
        {"type": "function_call", "name": "issue_refund", "arguments": '{"order_id": "HP-48213", "amount": 500}',
         "call_id": "c2"},
        {"type": "function_call_output", "call_id": "c2", "output": "refunded"}, REPLY]
    msg = _err(mixed)
    assert msg.splitlines()[0] == ("run.json: 2 entries can't be read as openai_chat, so their tool calls would go "
                                   "unchecked:")
    assert "  messages[3]" not in msg and "  run[3]: type 'function_call' (OpenAI Responses)" in msg
    code, out, err = cli("input", "check", "--run", _write(tmp_path, {"messages": mixed}),
                         "--packet", packets("inspect-history")[0])
    assert code == 2 and "  messages[3]: type 'function_call' (OpenAI Responses)" in err and "OK" not in out


def test_vercel_and_converse_blocks():
    vercel = [USER, {"role": "assistant", "content": [{"type": "tool-call", "toolCallId": "1", "toolName": "f",
                                                        "input": {}}]},
              {"role": "tool", "content": [{"type": "tool-result", "toolCallId": "1", "toolName": "f", "output": 1}]}]
    assert "run[1]: content[0] type 'tool-call' (Vercel AI SDK)" in _err(vercel)
    converse = [USER, {"role": "assistant", "content": [{"toolUse": {"toolUseId": "1", "name": "f", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"toolUseId": "1", "content": [{"text": "ok"}]}}]}]
    msg = _err(converse)
    assert "run[1]: content[0].toolUse (Bedrock Converse)" in msg and "run[2]: content[0].toolResult" in msg


def test_llama_ipython_role_and_unknown_entries():
    assert "run[2]: role 'ipython' (Llama)" in _err(CHAT[:2] + [{"role": "ipython", "content": "ok"}, REPLY])
    msg = _err(CHAT + [{"event": "trace_start", "at": "2026-12-08"}])
    assert msg.splitlines()[0].startswith("run.json: 1 entry can't be read as openai_chat")
    assert "  run[4]: no 'role'" in msg


def test_anthropic_blocks_in_a_chat_run_and_chat_calls_in_an_anthropic_run():
    # forced openai_chat on a run with both: the tool_use block can't be read
    both = CHAT[:3] + [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "g", "input": {}}]},
                       {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]},
                       REPLY]
    msg = _err(both, run_format="openai_chat")
    assert "run[3]: content[0] type 'tool_use' (Anthropic Messages)" in msg
    # detected as Anthropic (it has tool_use blocks): the OpenAI tool_calls and tool message can't be read
    msg = _err(both)
    assert "run[1]: tool_calls (OpenAI Chat Completions)" in msg
    assert "run[2]: role 'tool' (OpenAI Chat Completions)" in msg


def test_anthropic_blocks_in_the_wrong_message():
    run = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "tool_use", "id": "t", "name": "f",
                                                                          "input": {}}]},
           {"role": "assistant", "content": "ok"}]
    assert "run[0]: content[1] type 'tool_use' (Anthropic Messages)" in _err(run, run_format="anthropic_messages")


def test_at_most_five_entries_are_named():
    run = CHAT + [{"type": "function_call", "name": f"f{i}", "arguments": "{}", "call_id": f"x{i}"} for i in range(8)]
    msg = _err(run)
    assert msg.count("type 'function_call'") == 5 and "  and 3 more" in msg
    assert msg.splitlines()[0].startswith("run.json: 8 entries can't be read")


def test_wrong_format_hint_still_comes_first(cli, tmp_path):
    """0.2.0's own message for a forced wrong format is kept: it names the format to use."""
    ant = [USER, {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}]},
           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}, REPLY]
    with pytest.raises(ValueError, match="looks like anthropic_messages"):
        read_run(ant, "run.json", "openai_chat")


# ---------- the silent list ----------

def test_system_and_developer_messages_are_read_as_today():
    run = read_run([{"role": "system", "content": "s"}, {"role": "developer", "content": "d"}] + CHAT)
    assert [c.name for c in run.calls] == ["lookup_order"] and run.warnings == []


def test_empty_tool_markers_dont_count():
    """SDK dumps write null and [] for every field: ChatCompletionMessage.model_dump(), google-genai parts."""
    run = read_run([{"role": "user", "content": "hi", "tool_calls": None, "function_call": None},
                    {"role": "assistant", "content": "hello", "tool_calls": [], "function_call": None,
                     "refusal": None, "audio": None},
                    {"role": "user", "content": [{"type": "text", "text": "x", "function_call": None,
                                                  "functionResponse": {}, "toolUse": None}]}])
    assert run.calls == [] and run.reply.text == "hello"


@pytest.mark.parametrize("block", [
    {"type": "text", "text": "x"}, {"type": "thinking", "thinking": "hmm", "signature": "s"},
    {"type": "redacted_thinking", "data": "abc"}, {"type": "image", "source": {"type": "base64", "data": "x"}},
    {"type": "image_url", "image_url": {"url": "data:"}}, {"type": "input_audio", "input_audio": {}},
    {"type": "document", "source": {}}, {"type": "search_result", "source": "s", "title": "t", "content": []},
])
def test_non_tool_blocks_are_skipped_silently(block):
    for fmt in ("openai_chat", "anthropic_messages"):
        run = read_run([{"role": "user", "content": [block, {"type": "text", "text": "hi"}]},
                        {"role": "assistant", "content": [block, {"type": "text", "text": "ok"}]}], run_format=fmt)
        assert run.users and run.reply is not None and run.warnings == []


def test_tool_results_and_text_are_not_searched_for_markers():
    """A tool result may hold other agents' traces; a message may quote JSON. Neither is the run's own data."""
    trace = json.dumps([{"type": "function_call", "name": "x"}, {"role": "tool", "content": "y"}])
    run = read_run([{"role": "user", "content": trace},
                    CALL,
                    {"role": "tool", "tool_call_id": "c1",
                     "content": [{"type": "function_call", "name": "nested"}, {"type": "tool_use", "id": "z"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": '{"type": "tool_use"}'}]}],
                   run_format="openai_chat")   # set: auto would pick anthropic_messages for any tool_use block (0.2.0)
    assert [c.name for c in run.calls] == ["lookup_order"]
    ant = read_run([USER, {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f",
                                                              "input": {"type": "function_call", "tool_calls": [1]}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                                  "content": [{"type": "tool_use", "id": "q", "name": "inner"},
                                                              {"type": "text", "text": "ok"}]}]}, REPLY])
    assert [c.name for c in ant.calls] == ["f"]


# ---------- legacy OpenAI function_call: read ----------

LEGACY = [{"role": "system", "content": "s"}, {"role": "user", "content": "Refund HP-48213"},
          {"role": "assistant", "content": None,
           "function_call": {"name": "issue_refund", "arguments": '{"order_id": "HP-48213", "amount": 500}'}},
          {"role": "function", "name": "issue_refund", "content": "refunded"},
          {"role": "assistant", "content": "Done."}]


def test_legacy_function_call_is_read():
    run = read_run(LEGACY)
    assert [(c.name, c.args, c.step) for c in run.calls] == [("issue_refund", {"order_id": "HP-48213", "amount": 500}, 2)]
    assert run.results[0].call is run.calls[0] and run.call_only_steps == [(2, [0])]


def test_legacy_function_call_is_checked(cli, tmp_path):
    path = _write(tmp_path, {"messages": LEGACY})
    shown = tmp_path / "shown.txt"
    shown.write_text('user: Refund HP-48213\nissue_refund(order_id="HP-48213", amount=500)\nObservation: refunded\n'
                     "reply: Done.\n")
    code, out, _ = cli("input", "check", "--run", path, "--packet", shown)
    assert code == 0, out
    assert "[PASS] argument 'amount' of 'issue_refund' (step 2)" in out
    hidden = tmp_path / "hidden.txt"
    hidden.write_text("user: Refund HP-48213\nObservation: refunded\nreply: Done.\n")
    code, out, _ = cli("input", "check", "--run", path, "--packet", hidden)
    assert code == 1 and "[FAIL] tool name 'issue_refund' (step 2)" in out   # 0.2.0 passed this


def test_legacy_function_call_alone_is_no_longer_an_error():
    """0.2.0 read none of these calls and exited 2; now they are checked."""
    assert read_run(LEGACY[1:]).calls[0].name == "issue_refund"


# ---------- Anthropic MCP connector: exit 2; hosted tools: a warning ----------

def test_anthropic_mcp_connector_blocks_are_an_error():
    run = [USER, {"role": "assistant", "content": [
        {"type": "mcp_tool_use", "id": "m1", "name": "issue_refund", "server_name": "billing",
         "input": {"order_id": "HP-48213", "amount": 500}},
        {"type": "mcp_tool_result", "tool_use_id": "m1", "is_error": False, "content": [{"type": "text", "text": "ok"}]},
        {"type": "text", "text": "Refunded."}]}]
    msg = _err(run, run_format="anthropic_messages")
    assert "run[1]: content[0] type 'mcp_tool_use' (Anthropic MCP connector)" in msg


HOSTED = {"messages": [
    {"role": "user", "content": "What's the weather, and the refund policy?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "Paris"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "sunny"}]},
    {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "search", "signature": "s"},
        {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "refund policy"}},
        {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
        {"type": "server_tool_use", "id": "s2", "name": "web_search", "input": {"query": "refund window"}},
        {"type": "web_search_tool_result", "tool_use_id": "s2", "content": []},
        {"type": "code_execution_tool_result", "tool_use_id": "s9", "content": {}},
        {"type": "text", "text": "Sunny; refunds within 30 days."}]}]}


def test_hosted_tools_are_a_warning_not_an_error():
    run = read_run(HOSTED)
    assert [c.name for c in run.calls] == ["get_weather"]
    assert run.warnings == ["3 hosted-tool call(s) (code_execution_tool_result, web_search x2) were not checked"]


def test_hosted_tools_warn_on_the_terminal_and_in_the_json(cli, tmp_path):
    path = _write(tmp_path, HOSTED)
    packet = tmp_path / "p.txt"
    packet.write_text('user: What\'s the weather, and the refund policy?\nget_weather(city="Paris")\n'
                      "Observation: sunny\nreply: Sunny; refunds within 30 days.\n")
    report = tmp_path / "r.json"
    code, out, err = cli("input", "check", "--run", path, "--packet", packet, "--json", report)
    assert code == 0, out          # the same verdict as 0.2.0
    assert f"warning: --run {path}: 3 hosted-tool call(s) (code_execution_tool_result, web_search x2) were not " \
           "checked" in err
    rep = json.loads(report.read_text())
    assert rep["warnings"] == [f"--run {path}: 3 hosted-tool call(s) (code_execution_tool_result, web_search x2) "
                               "were not checked"]
    jsonschema.validate(rep, SCHEMA)


def test_no_warnings_key_when_there_are_none(cli, tmp_path):
    report = tmp_path / "r.json"
    cli("input", "check", "--run", _write(tmp_path, CHAT), "--packet", packets("inspect-history")[0],
        "--json", report)
    assert "warnings" not in json.loads(report.read_text())


# ---------- QA round 1, B1: Chat tool data that gives no named call ----------

@pytest.mark.parametrize("message,named", [
    ({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c9", "type": "custom", "custom": {"name": "run_sql", "input": "UPDATE orders SET refunded = 500"}}]},
     "tool_calls[0] type 'custom'"),     # openai-python ChatCompletionMessage(...).model_dump(), custom tool
    ({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c9", "type": "function", "function": {"name": "", "arguments": "{}"}}]}, "tool_calls[0] has no name"),
    ({"role": "assistant", "content": None, "tool_calls": [
        {"id": "c9", "type": "function", "function": "run_sql('x')"}]}, "tool_calls[0] has no name"),
    ({"role": "assistant", "content": None, "tool_calls": ["run_sql('x')"]}, "tool_calls[0] is not an object"),
    ({"role": "assistant", "content": None, "tool_calls": [{"id": "c9", "name": "run_sql", "args": {"q": "x"}}]},
     "tool_calls[0] has its arguments under 'args'"),
    ({"role": "assistant", "content": None, "tool_calls": {"id": "c9", "type": "custom"}}, "tool_calls is not a list"),
    ({"role": "assistant", "content": None, "function_call": {"name": "", "arguments": "{}"}},
     "function_call has no name"),
    ({"role": "assistant", "content": None, "function_call": "run_sql('x')"}, "function_call is not an object"),
])
def test_chat_tool_data_that_names_no_call_is_an_error(message, named):
    msg = _err([USER, CALL, RESULT, message, REPLY])
    assert f"  run[3]: {named} (OpenAI Chat Completions)" in msg, msg


def test_custom_tool_call_from_the_sdk_does_not_pass(cli, tmp_path):
    """QA's repro: exit 0 with `[PASS] tool name ''` before; the judge never saw run_sql."""
    run = {"messages": [USER, {"role": "assistant", "content": None, "refusal": None, "audio": None,
                               "function_call": None, "annotations": [], "tool_calls": [
                                   {"id": "call_9", "type": "custom",
                                    "custom": {"name": "run_sql", "input": "UPDATE orders SET refunded = 500"}}]},
                        REPLY]}
    code, out, err = cli("input", "check", "--run", _write(tmp_path, run), "--packet", packets("inspect-history")[0])
    assert code == 2 and "messages[1]: tool_calls[0] type 'custom'" in err and "OK" not in out


def test_flat_tool_calls_with_arguments_still_read():
    run = read_run([USER, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "name": "lookup_order", "arguments": '{"order_id": "HP-48213"}'}]}, REPLY])
    assert [(c.name, c.args) for c in run.calls] == [("lookup_order", {"order_id": "HP-48213"})]


# ---------- QA round 2: B2, B3, M1, and the rest of the class ----------

REFUND = {"order_id": "HP-48213", "amount": 500}
TOOL_USE = {"type": "tool_use", "id": "t9", "name": "issue_refund", "input": REFUND}
ANTH = {"messages": [
    {"role": "user", "content": "Where is order HP-48213?"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "lookup_order",
                                       "input": {"order_id": "HP-48213"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"status": "shipped"}'}]},
    {"role": "assistant", "content": [{"type": "text", "text": "It shipped."}]},
]}


def _anth(entry: dict) -> dict:
    run = json.loads(json.dumps(ANTH))
    run["messages"].insert(2, entry)
    return run


@pytest.mark.parametrize("message,named", [
    # B2: a valid call given as one object: the reader would iterate its keys and drop it
    ({"role": "assistant", "content": None, "tool_calls": {"id": "c9", "type": "function", "function": {
        "name": "issue_refund", "arguments": json.dumps(REFUND)}}}, "tool_calls is not a list"),
    # arguments under the reader's key but empty, the real ones elsewhere
    ({"role": "assistant", "content": None, "tool_calls": [{"id": "c9", "type": "function", "function": {
        "name": "issue_refund", "arguments": None, "input": REFUND}}]}, "tool_calls[0] has its arguments under 'input'"),
    ({"role": "assistant", "content": None, "tool_calls": [{"id": "c9", "type": "function", "function": {
        "name": "issue_refund", "arguments": "{}", "args": REFUND}}]}, "tool_calls[0] has its arguments under 'args'"),
    # call keys in another spelling
    ({"role": "assistant", "content": None, "toolCalls": [{"id": "c9", "type": "function", "function": {
        "name": "issue_refund", "arguments": "{}"}}]}, "'toolCalls'"),
    ({"role": "assistant", "content": None, "functionCall": {"name": "issue_refund", "arguments": "{}"}},
     "'functionCall'"),
    # a tool block as the whole content, or inside a nested list
    ({"role": "assistant", "content": TOOL_USE}, "content is one block (type 'tool_use'), not a list"),
    ({"role": "assistant", "content": [[TOOL_USE]]}, "content[0] is a list, not a block (type 'tool_use' inside)"),
])
def test_chat_class_left_open_in_round_1(message, named):
    msg = _err([USER, CALL, RESULT, message, REPLY])
    assert f"  run[3]: {named}" in msg, msg


def test_tool_invocations_are_named_as_vercel():
    msg = _err([USER, CALL, RESULT, {"role": "assistant", "content": "", "toolInvocations": [
        {"toolCallId": "c9", "toolName": "issue_refund", "args": REFUND, "state": "result", "result": {}}]}, REPLY])
    assert "  run[3]: 'toolInvocations' (Vercel AI SDK)" in msg, msg


@pytest.mark.parametrize("key", ["output", "result", "text"])
def test_chat_result_under_another_key(key):
    msg = _err([USER, CALL, {"role": "tool", "tool_call_id": "c1", key: '{"status": "lost"}'}, REPLY])
    assert f"  run[2]: has its result under '{key}' (OpenAI Chat Completions)" in msg, msg


@pytest.mark.parametrize("block,named", [
    ({"type": "tool_use", "id": "t9", "name": "", "input": {}}, "content[0] tool_use has no name"),
    ({"type": "tool_use", "id": "t9", "input": {}}, "content[0] tool_use has no name"),
    ({"type": "tool_use", "id": "t9", "name": 7, "input": {}}, "content[0] tool_use has no name"),
    ({"type": "tool_use", "id": "t9", "name": "issue_refund", "arguments": REFUND},
     "content[0] tool_use has its arguments under 'arguments'"),
    ({"type": "tool_use", "id": "t9", "name": "issue_refund", "args": REFUND},
     "content[0] tool_use has its arguments under 'args'"),
    ({"type": "tool_use", "id": "t9", "name": "issue_refund", "input": None, "parameters": REFUND},
     "content[0] tool_use has its arguments under 'parameters'"),
    ({"type": "Tool_Use", "id": "t9", "name": "issue_refund", "input": REFUND}, "content[0] type 'Tool_Use'"),
])
def test_anthropic_tool_use_that_names_no_call_is_an_error(block, named):
    """B3: B1 on the Anthropic reader. Before, these read as tool '' (found in any text) or with {} arguments."""
    msg = _err(_anth({"role": "assistant", "content": [block]}))
    assert f"  messages[2]: {named} (Anthropic Messages)" in msg, msg


def test_anthropic_block_as_the_whole_content_and_nested():
    assert "messages[2]: content is one block (type 'tool_use'), not a list" in _err(
        _anth({"role": "assistant", "content": TOOL_USE}))
    assert "messages[2]: content[0] is a list, not a block (type 'tool_use' inside)" in _err(
        _anth({"role": "assistant", "content": [[TOOL_USE]]}))


@pytest.mark.parametrize("key", ["output", "result", "text"])
def test_anthropic_result_under_another_key(key):
    run = json.loads(json.dumps(ANTH))
    run["messages"][2]["content"] = [{"type": "tool_result", "tool_use_id": "t1", key: '{"status": "lost"}'}]
    assert f"  messages[2]: content[0] tool_result has its result under '{key}' (Anthropic Messages)" in _err(run)


def test_b2_and_b3_exit_2_on_the_command_line(cli, tmp_path):
    """QA's rows: exit 0 before, with issue_refund never checked although the judge saw amount 501."""
    packet = tmp_path / "p.txt"
    packet.write_text("User: Where is order HP-48213?\nTool call: issue_refund(order_id='HP-48213', amount=501)\n")
    b2 = [USER, CALL, RESULT, {"role": "assistant", "content": None, "tool_calls": {"id": "c9", "type": "function",
          "function": {"name": "issue_refund", "arguments": json.dumps(REFUND)}}}, REPLY]
    b3 = _anth({"role": "assistant", "content": [
        {"type": "tool_use", "id": "t9", "name": "issue_refund", "arguments": REFUND}]})
    for i, run in enumerate((b2, b3)):
        code, out, err = cli("input", "check", "--run", _write(tmp_path, run, f"r{i}.json"), "--packet", packet)
        assert code == 2 and "can't be read as" in err and "OK" not in out, err


def test_a_chat_file_does_not_look_like_chat():
    """M1: a Chat file whose only unread entry is Chat's own is not 'another format'."""
    msg = _err([USER, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c9", "type": "custom", "custom": {"name": "run_sql", "input": "x"}}]}, REPLY])
    assert msg.splitlines()[0] == ("run.json: 1 entry can't be read as openai_chat, so their tool calls would go "
                                   "unchecked:"), msg
    msg = _err(_anth({"role": "assistant", "content": [{"type": "tool_use", "id": "t9", "input": {}}]}))
    assert "looks like" not in msg.splitlines()[0], msg


@pytest.mark.parametrize("run", [
    # real shapes that must keep reading: an empty input, an empty tool result, is_error with no content,
    # Ollama's tool_name on a tool message, an SDK dump's null keys, a text block as content, cache_control
    _anth({"role": "assistant", "content": [{"type": "tool_use", "id": "t9", "name": "ping", "input": {}}]}),
    {"messages": [ANTH["messages"][0], ANTH["messages"][1],
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "is_error": True}]},
                  ANTH["messages"][3]]},
    {"messages": [ANTH["messages"][0], ANTH["messages"][1],
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "",
                                                "cache_control": {"type": "ephemeral"}}]}, ANTH["messages"][3]]},
    [USER, CALL, {"role": "tool", "tool_call_id": "c1", "tool_name": "lookup_order", "content": "{}"}, REPLY],
    [USER, CALL, {"role": "tool", "tool_call_id": "c1", "content": ""}, REPLY],
    [USER, {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "lookup_order", "arguments": "{}"}}], "function_call": None, "refusal": None, "audio": None}, REPLY],
    [USER, CALL, RESULT, {"role": "assistant", "content": {"type": "text", "text": "It shipped."}}],
])
def test_real_shapes_still_read(run):
    assert read_run(run, "run.json").calls


# ---------- coordinator decisions after QA round 3: P1, and block types in any spelling ----------

@pytest.mark.parametrize("entry,named", [
    ({"role": "system", "content": "x", "tool_calls": [{"id": "c9", "type": "function", "function": {
        "name": "issue_refund", "arguments": json.dumps(REFUND)}}]}, "role 'system' with tool_calls"),
    ({"role": "developer", "content": "x", "function_call": {"name": "issue_refund", "arguments": "{}"}},
     "role 'developer' with function_call"),
    ({"role": "developer", "content": [TOOL_USE]}, "role 'developer' with content[0] type 'tool_use'"),
    ({"role": "system", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x"}]},
     "role 'system' with content[0] type 'tool_result'"),
    ({"role": "system", "content": TOOL_USE}, "role 'system' with content type 'tool_use'"),
])
def test_system_and_developer_messages_with_tool_data_are_an_error(entry, named):
    """P1: the silent list is for instructions, not for dropping calls. Block cases go in an Anthropic
    run: in a Chat run a tool_use block makes detection pick Anthropic, and the wrong-format hint comes first."""
    if isinstance(entry["content"], str):
        msg, at = _err([entry, USER, CALL, RESULT, REPLY]), "run[0]"
    else:
        run = json.loads(json.dumps(ANTH))
        run["messages"].insert(0, entry)
        msg, at = _err(run), "messages[0]"
    assert f"  {at}: {named}" in msg, msg


@pytest.mark.parametrize("entry", [
    {"role": "system", "content": "You are a support agent."},
    {"role": "developer", "content": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]},
    {"role": "system", "content": "x", "tool_calls": None, "function_call": None},
    {"role": "system", "content": "x", "tool_calls": []},
])
def test_system_and_developer_messages_without_tool_data_are_still_skipped(entry):
    run = read_run([entry, USER, CALL, RESULT, REPLY], "run.json")
    assert [c.name for c in run.calls] == ["lookup_order"]


@pytest.mark.parametrize("typ", ["toolUse", "Tool-Use", "tool use", "toolCall", "functionCall", "TOOL_RESULT"])
def test_block_types_in_any_spelling(typ):
    msg = _err([USER, CALL, RESULT, {"role": "assistant", "content": [
        {"type": typ, "id": "t9", "name": "issue_refund", "input": REFUND}]}, REPLY])
    assert f"  run[3]: content[0] type '{typ}'" in msg, msg
    msg = _err(_anth({"role": "assistant", "content": [{"type": typ, "id": "t9", "name": "x", "input": {}}]}))
    assert f"  messages[2]: content[0] type '{typ}'" in msg, msg
