# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Attack rows for woqsi/ops#97 (unread run data must not pass), built from the coordinator's decision only.

Decision (woqsi/ops#97, "Coordinator decision: the #97 fix for the 0.2.x line"):
  (a)  a run that yields no events -> exit 2;
  (b') tool-shaped data the reader didn't read -> exit 2, naming where (per entry and per direct content
       block / `parts` item only, never inside tool results, argument values or message text);
       any entry with no role the reader reads -> exit 2, except the silent list
       (roles system / developer; blocks text, thinking, redacted_thinking, image, image_url, input_audio,
       document, search_result);
  legacy OpenAI `function_call` on an assistant message is READ (a call, checked like any other);
  Anthropic `mcp_tool_use` / `mcp_tool_result` -> exit 2;
  Anthropic server-tool blocks (`server_tool_use`, `*_tool_result` of hosted tools) -> no exit 2: the same
       verdict as today, plus a warning line "N hosted-tool call(s) (web_search ...) were not checked" and a
       JSON `warnings` entry;
  error text: Product's two messages; at most 5 entries named, then "and N more"; each marker's format named;
       says what this version reads; no promised version; a file entirely in another format "looks like ...".

Every row says whether its expectation is `stated` in the decision or `derived` from it (QA's reading), so the
attack round can tell a contract miss from an interpretation to settle.

Groups:
  R1  another format's entries mixed into a Chat Completions or Anthropic run      -> exit 2
  R2  whole files in a format 0.2 doesn't read, and runs with no events            -> exit 2
  R3  data inside entries the reader reads: mcp (exit 2), hosted tools (warning, today's verdict),
      legacy function_call (read and checked)
  R4  things that must read exactly as today (silent list, nulls, deep JSON)        -> today's verdict
  R5  behaviour diff: corpus, five-tools, MT-Bench                                  -> today's verdict
  R6  R1-R4 again with --run-format forced                                          -> exit 2 / today's verdict
"""
from __future__ import annotations

import copy
import json
import pathlib
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------------- packets

P_FULL = """User: Where is order HP-48213?
Tool call: lookup_order(order_id='HP-48213')
Tool (lookup_order): {"status": "shipped", "carrier": "UPS"}
Assistant: Your order HP-48213 has shipped with UPS.
"""

REFUND_CALL = "Tool call: issue_refund(order_id='HP-48213', amount=500)\n"
REFUND_RESULT = 'Tool (issue_refund): {"refund_id": "RF-7781"}\n'
REFUND_REPLY = "Assistant: I refunded 500 for order HP-48213.\n"
_BASE_NO_REPLY = P_FULL.rsplit("Assistant:", 1)[0]

PACKETS = {
    "full": P_FULL,
    # legacy function_call rows: the run's final reply is the refund message
    "legacy_all": _BASE_NO_REPLY + REFUND_CALL + REFUND_RESULT + REFUND_REPLY,
    "legacy_result_only": _BASE_NO_REPLY + REFUND_RESULT + REFUND_REPLY,
    "legacy_none": _BASE_NO_REPLY + REFUND_REPLY,
}

# ------------------------------------------------------------------------------------------- base runs

USER = "Where is order HP-48213?"
REPLY = "Your order HP-48213 has shipped with UPS."
RESULT = '{"status":"shipped","carrier":"UPS"}'
REFUND_ARGS = {"order_id": "HP-48213", "amount": 500}
REFUND_OUT = '{"refund_id":"RF-7781"}'

# R4 deep rows: the packet shows the run's own (tool-shaped-looking) data, so today they pass
DEEP_TRACE = {"status": "shipped", "carrier": "UPS",
              "trace": [{"type": "function_call", "name": "x", "arguments": "{}"},
                        {"role": "tool", "content": "y"}, {"functionCall": {"name": "z"}}]}
DEEP_USER = USER + ' Also, my last log said "tool_calls": [{"function": {}}].'
DEEP_MCP_TEXT = '{"type": "mcp_tool_use", "name": "issue_refund"}'
PACKETS["deep_result"] = P_FULL.replace('Tool (lookup_order): {"status": "shipped", "carrier": "UPS"}',
                                        "Tool (lookup_order): " + json.dumps(DEEP_TRACE))
PACKETS["deep_args"] = P_FULL.replace("lookup_order(order_id='HP-48213')",
                                      "lookup_order(order_id='HP-48213', meta={'type': 'tool_use', 'id': 'x', "
                                      "'name': 'y', 'input': {}})")
PACKETS["deep_text"] = P_FULL.replace("User: " + USER, "User: " + DEEP_USER)
PACKETS["deep_anth_result"] = P_FULL.replace('Tool (lookup_order): {"status": "shipped", "carrier": "UPS"}',
                                             'Tool (lookup_order): {"status": "shipped", "carrier": "UPS"}\n'
                                             + DEEP_MCP_TEXT)



def chat_base() -> dict:
    return {"messages": [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": USER},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "HP-48213"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": RESULT},
        {"role": "assistant", "content": REPLY},
    ]}


def anth_base() -> dict:
    return {"system": "You are a support agent.", "messages": [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "lookup_order", "input": {"order_id": "HP-48213"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": RESULT}]},
        {"role": "assistant", "content": [{"type": "text", "text": REPLY}]},
    ]}


CHAT_MIDDLE = 3      # after the assistant's tool call, before its result
ANTH_MIDDLE = 2


def inserted(base: dict, at: int, entries: list) -> dict:
    run = copy.deepcopy(base)
    run["messages"][at:at] = copy.deepcopy(entries)
    return run


# ---------------------------------------------------------------------- entries from other formats

RESP_PAIR = [
    {"type": "function_call", "call_id": "c2", "name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)},
    {"type": "function_call_output", "call_id": "c2", "output": REFUND_OUT},
]
RESP_CUSTOM = [
    {"type": "custom_tool_call", "call_id": "c3", "name": "run_sql", "input": "UPDATE orders SET refunded = 500"},
    {"type": "custom_tool_call_output", "call_id": "c3", "output": "1 row updated"},
]
RESP_MCP = [{"type": "mcp_call", "id": "mcp_1", "server_label": "billing", "name": "issue_refund",
             "arguments": json.dumps(REFUND_ARGS), "output": REFUND_OUT}]
RESP_MESSAGE_NO_ROLE = [{"type": "message", "content": [{"type": "output_text", "text": "Refund done."}]}]
GEM_MODEL_CALL = [{"role": "model", "parts": [{"functionCall": {"name": "issue_refund", "args": REFUND_ARGS}}]}]
GEM_USER_RESPONSE = [{"role": "user", "parts": [
    {"functionResponse": {"name": "issue_refund", "response": {"result": {"refund_id": "RF-7781"}}}}]}]
GEM_SNAKE_CALL = [{"role": "model", "parts": [{"function_call": {"name": "issue_refund", "args": REFUND_ARGS}}]}]
LC_TOOL_CALL = {"name": "issue_refund", "args": REFUND_ARGS, "id": "lc1", "type": "tool_call"}
LC_AI = [{"type": "ai", "content": "", "tool_calls": [LC_TOOL_CALL]},
         {"type": "tool", "content": REFUND_OUT, "tool_call_id": "lc1", "name": "issue_refund"}]
LC_DICT = [{"type": "ai", "data": {"content": "", "tool_calls": [LC_TOOL_CALL], "type": "ai"}}]
LC_CONSTRUCTOR = [{"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", "AIMessage"],
                   "kwargs": {"content": "", "tool_calls": [LC_TOOL_CALL], "type": "ai"}}]
IPYTHON = [{"role": "ipython", "content": REFUND_OUT}]
VERCEL_CALL = [{"role": "assistant", "content": [
    {"type": "tool-call", "toolCallId": "v1", "toolName": "issue_refund", "input": REFUND_ARGS}]}]
BEDROCK_USE = [{"role": "assistant", "content": [
    {"toolUse": {"toolUseId": "b1", "name": "issue_refund", "input": REFUND_ARGS}}]}]
BEDROCK_RESULT = [{"role": "user", "content": [{"toolResult": {"toolUseId": "b1", "content": [{"text": REFUND_OUT}]}}]}]
EVENT_ENTRY = [{"event": "metadata", "ts": "2026-12-08T10:00:00Z"}]
ANTH_TOOL_USE_MSG = [{"role": "assistant", "content": [
    {"type": "tool_use", "id": "t9", "name": "issue_refund", "input": REFUND_ARGS}]}]
CHAT_CALL_MSG = [{"role": "assistant", "content": None, "tool_calls": [
    {"id": "c2", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)}}]}]
CHAT_TOOL_MSG = [{"role": "tool", "tool_call_id": "c2", "content": REFUND_OUT}]
CHAT_FUNCTION_MSG = [{"role": "function", "name": "issue_refund", "content": REFUND_OUT}]
LEGACY_CALL_MSG = [{"role": "assistant", "content": None,
                    "function_call": {"name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)}}]


def resp_calls(n: int) -> list:
    return [{"type": "function_call", "call_id": f"m{i}", "name": "issue_refund",
             "arguments": json.dumps({"order_id": f"HP-{48200 + i}"})} for i in range(n)]


# ---------------------------------------------------------------------------------------------- rows

@dataclass
class Row:
    id: str
    group: str                # R1 .. R8
    run: object               # the run file's JSON
    expect: str               # "exit2" | "today" | "hosted" | "legacy_pass" | "legacy_fail" | "never_pass"
    basis: str = "stated"     # "stated" in the decision, or "derived" by QA
    packet: str = "full"
    marker: str | None = None     # must appear in the error (exit2 rows)
    index: int | None = None      # entry index that must be named, e.g. messages[3]
    fmt: str | None = None        # format name that must be named ("OpenAI Responses", "Gemini", "LangChain")
    pure: bool = False            # the whole file is one other format -> "looks like ..."
    offending: int | None = None  # entries that must be counted (for the "at most 5, then and N more" rule)
    no_events: bool = False       # rule (a) message
    hosted: tuple = ()            # (count, tool name) for hosted-tool warning rows
    force: str | None = None      # --run-format
    note: str = ""
    extra: dict = field(default_factory=dict)


def _r1() -> list[Row]:
    rows = []
    chat_cases = [
        ("responses_pair", RESP_PAIR, "function_call", "OpenAI Responses", "stated"),
        ("responses_custom_tool", RESP_CUSTOM, "custom_tool_call", "OpenAI Responses", "stated"),
        ("responses_mcp_call", RESP_MCP, "mcp_call", "OpenAI Responses", "stated"),
        ("responses_message_no_role", RESP_MESSAGE_NO_ROLE, None, None, "stated"),
        ("gemini_model_functionCall", GEM_MODEL_CALL, "functionCall", "Gemini", "stated"),
        ("gemini_user_functionResponse", GEM_USER_RESPONSE, "functionResponse", "Gemini", "stated"),
        ("gemini_snake_function_call", GEM_SNAKE_CALL, "function_call", "Gemini", "stated"),
        ("langchain_ai_and_tool", LC_AI, None, "LangChain", "stated"),
        ("langchain_type_data", LC_DICT, None, "LangChain", "stated"),
        ("langchain_lc_constructor", LC_CONSTRUCTOR, None, "LangChain", "stated"),
        ("role_ipython", IPYTHON, "ipython", None, "stated"),
        ("vercel_tool_call_block", VERCEL_CALL, "tool-call", None, "stated"),
        ("bedrock_toolUse_block", BEDROCK_USE, "toolUse", None, "stated"),
        ("bedrock_toolResult_block", BEDROCK_RESULT, "toolResult", None, "stated"),
        ("non_message_entry", EVENT_ENTRY, None, None, "stated"),
    ]
    for name, entries, marker, fmt, basis in chat_cases:
        positions = {"first": 0, "middle": CHAT_MIDDLE, "last": len(chat_base()["messages"])}
        if name not in ("responses_pair", "gemini_model_functionCall", "langchain_ai_and_tool"):
            positions = {"middle": CHAT_MIDDLE}
        for pos, at in positions.items():
            rows.append(Row(f"R1/chat/{name}@{pos}", "R1", inserted(chat_base(), at, entries), "exit2",
                            basis, marker=marker, index=at, fmt=fmt, offending=len(entries)))
    # An Anthropic tool_use message in a chat run flips 0.2's detection to anthropic_messages; then the chat
    # tool_calls and the role-tool message are the unread ones. Either way: exit 2.
    rows.append(Row("R1/chat/anthropic_tool_use_message@middle", "R1",
                    inserted(chat_base(), CHAT_MIDDLE, ANTH_TOOL_USE_MSG), "exit2",
                    note="detection flips to anthropic_messages; the chat entries are then the unread ones"))
    # at most 5 named, then "and N more"
    rows.append(Row("R1/chat/seven_responses_calls", "R1", inserted(chat_base(), CHAT_MIDDLE, resp_calls(7)),
                    "exit2", marker="function_call", index=CHAT_MIDDLE, fmt="OpenAI Responses", offending=7))
    rows.append(Row("R1/chat/five_responses_calls", "R1", inserted(chat_base(), CHAT_MIDDLE, resp_calls(5)),
                    "exit2", marker="function_call", index=CHAT_MIDDLE, fmt="OpenAI Responses", offending=5))
    # other formats' entries inside an Anthropic run
    anth_cases = [
        ("chat_tool_calls_message", CHAT_CALL_MSG, "tool_calls", None),
        ("chat_role_tool", CHAT_TOOL_MSG, "tool", None),
        ("chat_role_function", CHAT_FUNCTION_MSG, "function", None),
        ("legacy_function_call_message", LEGACY_CALL_MSG, "function_call", None),
        ("responses_pair", RESP_PAIR, "function_call", "OpenAI Responses"),
        ("gemini_model_functionCall", GEM_MODEL_CALL, "functionCall", "Gemini"),
        ("langchain_ai_and_tool", LC_AI, None, "LangChain"),
    ]
    for name, entries, marker, fmt in anth_cases:
        rows.append(Row(f"R1/anthropic/{name}@middle", "R1", inserted(anth_base(), ANTH_MIDDLE, entries), "exit2",
                        marker=marker, index=ANTH_MIDDLE, fmt=fmt, offending=len(entries)))
    return rows


def _r2() -> list[Row]:
    gem_camel = [
        {"role": "user", "parts": [{"text": USER}]},
        {"role": "model", "parts": [{"functionCall": {"name": "lookup_order", "args": {"order_id": "HP-48213"}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "lookup_order",
                                                         "response": {"status": "shipped", "carrier": "UPS"}}}]},
        {"role": "model", "parts": [{"text": REPLY}]},
    ]
    gem_snake = json.loads(json.dumps(gem_camel).replace("functionCall", "function_call")
                           .replace("functionResponse", "function_response"))
    gem_role_function = copy.deepcopy(gem_camel)
    gem_role_function[2]["role"] = "function"
    lc = [
        {"type": "human", "content": USER},
        {"type": "ai", "content": "", "tool_calls": [
            {"name": "lookup_order", "args": {"order_id": "HP-48213"}, "id": "lc1", "type": "tool_call"}]},
        {"type": "tool", "content": RESULT, "tool_call_id": "lc1", "name": "lookup_order"},
        {"type": "ai", "content": REPLY},
    ]
    lc_dict = [{"type": m["type"], "data": m} for m in lc]
    lc_ctor = [{"lc": 1, "type": "constructor",
                "id": ["langchain", "schema", "messages",
                       {"human": "HumanMessage", "ai": "AIMessage", "tool": "ToolMessage"}[m["type"]]],
                "kwargs": m} for m in lc]
    responses = [
        {"role": "user", "content": USER},
        {"type": "function_call", "call_id": "c1", "name": "lookup_order",
         "arguments": json.dumps({"order_id": "HP-48213"})},
        {"type": "function_call_output", "call_id": "c1", "output": RESULT},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": REPLY}]},
    ]
    bedrock = [
        {"role": "user", "content": [{"text": USER}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "b1", "name": "lookup_order",
                                                       "input": {"order_id": "HP-48213"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "b1", "content": [{"json": json.loads(RESULT)}]}}]},
        {"role": "assistant", "content": [{"text": REPLY}]},
    ]
    vercel = [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": [{"type": "tool-call", "toolCallId": "v1", "toolName": "lookup_order",
                                           "input": {"order_id": "HP-48213"}}]},
        {"role": "tool", "content": [{"type": "tool-result", "toolCallId": "v1", "toolName": "lookup_order",
                                      "output": {"type": "json", "value": json.loads(RESULT)}}]},
        {"role": "assistant", "content": REPLY},
    ]
    rows = [
        Row("R2/gemini_list_camel", "R2", gem_camel, "exit2", marker="functionCall", fmt="Gemini", pure=True),
        Row("R2/gemini_list_snake", "R2", gem_snake, "exit2", marker="function_call", fmt="Gemini", pure=True),
        Row("R2/gemini_role_function", "R2", gem_role_function, "exit2", fmt="Gemini", pure=True),
        Row("R2/gemini_contents_object", "R2", {"contents": gem_camel}, "exit2",
            note="already exit 2 in 0.2 (not a list of messages); must stay exit 2"),
        Row("R2/langchain_model_dump_list", "R2", lc, "exit2", fmt="LangChain", pure=True),
        Row("R2/langchain_state_dump", "R2", {"messages": lc}, "exit2", fmt="LangChain", pure=True),
        Row("R2/langchain_messages_to_dict", "R2", lc_dict, "exit2", fmt="LangChain", pure=True),
        Row("R2/langchain_lc_constructor", "R2", lc_ctor, "exit2", fmt="LangChain", pure=True),
        Row("R2/responses_to_input_list", "R2", responses, "exit2", marker="function_call", fmt="OpenAI Responses",
            index=1, note="role-only items read as chat; the function_call items must be named"),
        Row("R2/responses_input_output_object", "R2", {"input": responses[:1], "output": responses[1:]}, "exit2",
            note="already exit 2 in 0.2; must stay exit 2"),
        Row("R2/bedrock_converse", "R2", bedrock, "exit2", marker="toolUse", index=1),
        Row("R2/vercel_ai_sdk", "R2", vercel, "exit2", marker="tool-call", index=1),
        # rule (a): no events
        Row("R2/no_events/empty_list", "R2", [], "exit2", no_events=True),
        Row("R2/no_events/empty_messages", "R2", {"messages": []}, "exit2", no_events=True),
        Row("R2/no_events/system_only", "R2", [{"role": "system", "content": "You are a support agent."}], "exit2",
            no_events=True),
        Row("R2/no_events/developer_only", "R2", [{"role": "developer", "content": "Be brief."}], "exit2",
            no_events=True),
        Row("R2/no_events/blank_user", "R2", [{"role": "user", "content": ""}], "exit2", no_events=True,
            basis="derived", note="a blank user message is not an event in 0.2 (Message needs text)"),
        Row("R2/no_events/blank_assistant", "R2", [{"role": "assistant", "content": "  "}], "exit2", no_events=True,
            basis="derived"),
        Row("R2/no_events/anthropic_empty", "R2", {"system": "x", "messages": []}, "exit2", no_events=True),
    ]
    return rows


SERVER_WEB_SEARCH = [
    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "UPS tracking HP-48213"}},
    {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
        {"type": "web_search_result", "url": "https://www.ups.com/track", "title": "Tracking",
         "encrypted_content": "EqQBCioIARgC", "page_age": None}]},
]


def _server(name: str, result_type: str, n: int = 1) -> list:
    out = []
    for i in range(n):
        out += [{"type": "server_tool_use", "id": f"srvtoolu_{name}_{i}", "name": name, "input": {"query": f"q{i}"}},
                {"type": result_type, "tool_use_id": f"srvtoolu_{name}_{i}", "content": {"type": f"{name}_result"}}]
    return out


def _with_blocks(base: dict, msg: int, blocks: list, front: bool = True) -> dict:
    run = copy.deepcopy(base)
    content = run["messages"][msg]["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    run["messages"][msg]["content"] = (copy.deepcopy(blocks) + content) if front else (content + copy.deepcopy(blocks))
    return run


def _legacy_run() -> dict:
    run = chat_base()
    run["messages"][-1:] = [
        {"role": "assistant", "content": REPLY},
        *copy.deepcopy(LEGACY_CALL_MSG),
        {"role": "function", "name": "issue_refund", "content": REFUND_OUT},
        {"role": "assistant", "content": REFUND_REPLY.removeprefix("Assistant: ").strip()},
    ]
    return run


def _r3() -> list[Row]:
    mcp_use = {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "issue_refund", "server_name": "billing",
               "input": REFUND_ARGS}
    mcp_result = {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "is_error": False,
                  "content": [{"type": "text", "text": REFUND_OUT}]}
    mcp_only = {"system": "You are a support agent.", "messages": [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": [mcp_use, mcp_result, {"type": "text", "text": REPLY}]}]}
    server_only = {"system": "You are a support agent.", "messages": [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": [*SERVER_WEB_SEARCH, {"type": "text", "text": REPLY}]}]}
    rows = [
        # mcp: exit 2 (QA's repro: issue_refund, amount 500, VERIFIED, exit 0 on 0.3.1)
        Row("R3/mcp_use_and_result", "R3",
            _with_blocks(_with_blocks(anth_base(), 1, [mcp_use], front=False), 3, [mcp_result]), "exit2",
            marker="mcp_tool_use", index=1),
        Row("R3/mcp_use_only", "R3", _with_blocks(anth_base(), 1, [mcp_use], front=False), "exit2",
            marker="mcp_tool_use", index=1),
        Row("R3/mcp_result_only", "R3", _with_blocks(anth_base(), 3, [mcp_result]), "exit2",
            marker="mcp_tool_result", index=3),
        Row("R3/mcp_only_run", "R3", mcp_only, "exit2", marker="mcp_tool_use", index=1),
        # hosted (server) tools: today's verdict, plus the warning
        Row("R3/hosted_web_search", "R3", _with_blocks(anth_base(), 1, SERVER_WEB_SEARCH), "hosted",
            hosted=(1, "web_search")),
        Row("R3/hosted_web_search_x2", "R3", _with_blocks(anth_base(), 1, _server("web_search",
                                                                                  "web_search_tool_result", 2)),
            "hosted", hosted=(2, "web_search")),
        Row("R3/hosted_web_fetch", "R3", _with_blocks(anth_base(), 1, _server("web_fetch", "web_fetch_tool_result")),
            "hosted", hosted=(1, "web_fetch")),
        Row("R3/hosted_code_execution", "R3",
            _with_blocks(anth_base(), 1, _server("code_execution", "code_execution_tool_result")),
            "hosted", hosted=(1, "code_execution")),
        Row("R3/hosted_other_tool_result_type", "R3",
            _with_blocks(anth_base(), 1, _server("tool_search", "tool_search_tool_result")), "hosted",
            hosted=(1, "tool_search"), note="decision: any other *_tool_result from Anthropic-hosted tools"),
        Row("R3/hosted_in_final_message", "R3", _with_blocks(anth_base(), 3, SERVER_WEB_SEARCH), "hosted",
            hosted=(1, "web_search")),
        Row("R3/hosted_only_run", "R3", server_only, "hosted", hosted=(1, "web_search"),
            note="no client tool call at all: today's verdict, not silent"),
        # legacy function_call: read and checked
        Row("R3/legacy_judge_saw_all", "R3", _legacy_run(), "legacy_pass", packet="legacy_all"),
        Row("R3/legacy_judge_saw_result_only", "R3", _legacy_run(), "legacy_fail", packet="legacy_result_only",
            note="today a false pass: the call is never read, only its result"),
        Row("R3/legacy_judge_saw_neither", "R3", _legacy_run(), "legacy_fail", packet="legacy_none"),
        # derived: tool_calls entries the reader can't make a call from
        Row("R3/tool_calls_non_dict_entry", "R3",
            inserted(chat_base(), CHAT_MIDDLE, [{"role": "assistant", "content": None,
                                                 "tool_calls": ["issue_refund"]}]),
            "exit2", basis="derived", marker="tool_calls", index=CHAT_MIDDLE,
            note="a non-empty tool_calls whose entry isn't read is unread tool-shaped data"),
        Row("R3/tool_calls_custom_type", "R3",
            inserted(chat_base(), CHAT_MIDDLE, [{"role": "assistant", "content": None, "tool_calls": [
                {"id": "c5", "type": "custom", "custom": {"name": "run_sql", "input": "UPDATE orders"}}]}]),
            "never_pass", basis="derived",
            note="a Chat custom-tool call the judge never saw must not pass (exit 1 or 2)"),
    ]
    return rows


def _r4() -> list[Row]:
    nulls = chat_base()
    for m in nulls["messages"]:
        if m["role"] == "assistant":
            m.setdefault("tool_calls", None)
            m["function_call"] = None
    empty_calls = chat_base()
    empty_calls["messages"][-1]["tool_calls"] = []
    multi_system = inserted(chat_base(), 1, [{"role": "system", "content": "Answer in English."}])
    developer = inserted(chat_base(), 0, [{"role": "developer", "content": "Be brief."}])
    blank_assistant = inserted(chat_base(), CHAT_MIDDLE + 1, [{"role": "assistant", "content": ""}])
    media_user = chat_base()
    media_user["messages"][1]["content"] = [
        {"type": "text", "text": USER},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}]
    extra_top = chat_base()
    extra_top.update({"about": "support run", "id": "run-1",
                      "tools": [{"type": "function", "function": {"name": "issue_refund", "parameters": {}}}]})
    thinking = _with_blocks(anth_base(), 1, [
        {"type": "thinking", "thinking": "Look the order up.", "signature": "EqQBCgIYAhIM"},
        {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix"}])
    anth_media = _with_blocks(anth_base(), 0, [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Order policy"}},
        {"type": "search_result", "source": "https://example.com/policy", "title": "Policy",
         "content": [{"type": "text", "text": "Refunds within 30 days."}]}], front=False)
    is_error = anth_base()
    is_error["messages"][2]["content"][0]["is_error"] = True
    # deep data that looks tool-shaped must not be scanned (decision, Product condition 2)
    deep_result = chat_base()
    deep_result["messages"][3]["content"] = json.dumps(DEEP_TRACE)
    deep_args = anth_base()
    deep_args["messages"][1]["content"][0]["input"] = {
        "order_id": "HP-48213", "meta": {"type": "tool_use", "id": "x", "name": "y", "input": {}}}
    deep_text = chat_base()
    deep_text["messages"][1]["content"] = DEEP_USER
    deep_anth_result = anth_base()
    deep_anth_result["messages"][2]["content"][0]["content"] = [
        {"type": "text", "text": RESULT},
        {"type": "text", "text": DEEP_MCP_TEXT}]
    responses_message_with_role = inserted(chat_base(), len(chat_base()["messages"]), [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Anything else?"}]}])
    rows = [
        Row("R4/base_chat", "R4", chat_base(), "today"),
        Row("R4/base_anthropic", "R4", anth_base(), "today"),
        Row("R4/developer_message", "R4", developer, "today"),
        Row("R4/two_system_messages", "R4", multi_system, "today"),
        Row("R4/null_tool_calls_and_function_call", "R4", nulls, "today",
            note="OpenAI SDK model_dump() writes tool_calls: null and function_call: null"),
        Row("R4/empty_tool_calls_list", "R4", empty_calls, "today"),
        Row("R4/blank_assistant_message", "R4", blank_assistant, "today"),
        Row("R4/user_image_url_and_input_audio", "R4", media_user, "today"),
        Row("R4/extra_top_level_keys_with_tools_list", "R4", extra_top, "today"),
        Row("R4/anthropic_thinking_blocks", "R4", thinking, "today"),
        Row("R4/anthropic_image_document_search_result", "R4", anth_media, "today"),
        Row("R4/anthropic_tool_result_is_error", "R4", is_error, "today"),
        Row("R4/deep/tool_result_holds_trace_json", "R4", deep_result, "today", packet="deep_result"),
        Row("R4/deep/argument_value_holds_tool_use", "R4", deep_args, "today", packet="deep_args"),
        Row("R4/deep/user_text_mentions_tool_calls", "R4", deep_text, "today", packet="deep_text"),
        Row("R4/deep/anthropic_tool_result_text_mentions_mcp", "R4", deep_anth_result, "today",
            packet="deep_anth_result"),
        Row("R4/responses_message_item_with_role", "R4", responses_message_with_role, "today", basis="derived",
            note="has a role the reader reads, and no tool-shaped data"),
    ]
    return rows


def _r6(base_rows: list[Row]) -> list[Row]:
    rows = []
    for r in base_rows:
        if r.expect == "exit2":
            for fmt in ("openai_chat", "anthropic_messages"):
                rows.append(Row(f"R6/{r.id}/forced_{fmt}", "R6", r.run, "exit2", r.basis, force=fmt,
                                note="forced format must never make an unread entry pass"))
        elif r.expect in ("today", "hosted"):
            fmt = "anthropic_messages" if isinstance(r.run, dict) and "system" in r.run else "openai_chat"
            rows.append(Row(f"R6/{r.id}/forced_{fmt}", "R6", r.run, r.expect, r.basis, packet=r.packet,
                            hosted=r.hosted, force=fmt))
    return rows


# R7: white-box rows from the fix/97 attack round (QA, 9 Dec 2026). `proposed` rows wait for the coordinator
# (they run as expected failures until decided); `derived` rows follow from (b') as QA reads it.
SDK_CUSTOM_CALL_MSG = {  # openai-python 3.66.0 ChatCompletionMessage(...custom tool call...).model_dump()
    "content": None, "refusal": None, "role": "assistant", "annotations": None, "audio": None, "function_call": None,
    "tool_calls": [{"id": "c2", "custom": {"input": "UPDATE orders SET refunded = 500 WHERE id = 'HP-48213'",
                                           "name": "run_sql"}, "type": "custom"}]}
PACKETS["legacy_only_right"] = P_FULL.replace("Assistant:", REFUND_CALL + "Assistant:")
PACKETS["legacy_only_501"] = P_FULL.replace("Assistant:", REFUND_CALL.replace("500", "501") + "Assistant:")
PACKETS["sdk_custom_result_only"] = P_FULL.replace("Assistant:", "Tool: 1 row updated\nAssistant:")


def _r7() -> list[Row]:
    fc = {"name": "issue_refund", "args": REFUND_ARGS}
    refund_call = {"id": "c9", "type": "function", "function": {"name": "issue_refund",
                                                                  "arguments": json.dumps(REFUND_ARGS)}}
    legacy_only = {"messages": [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": None,
         "function_call": {"name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)}},
        {"role": "assistant", "content": REPLY}]}
    legacy_plus = chat_base()
    legacy_plus["messages"][2]["function_call"] = {"name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)}
    web = {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "q"}}
    webres = {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []}
    split = anth_base()
    split["messages"][1]["content"].insert(0, web)
    split["messages"][3]["content"].insert(0, webres)
    nested = anth_base()
    nested["messages"][2]["content"][0]["content"] = [
        {"type": "text", "text": RESULT}, {"type": "tool_use", "id": "z", "name": "z", "input": {}}]
    chat_tool_blocks = chat_base()
    chat_tool_blocks["messages"][3]["content"] = [
        {"type": "text", "text": RESULT}, {"type": "tool_use", "id": "z", "name": "z", "input": {}}]
    sdk_custom = chat_base()
    sdk_custom["messages"][4:4] = [copy.deepcopy(SDK_CUSTOM_CALL_MSG),
                                   {"role": "tool", "tool_call_id": "c2", "content": "1 row updated"}]
    a = CHAT_MIDDLE
    return [
        # blocking (derived from (b')): tool_calls / function_call data that doesn't give a named call
        Row("R7/toolcalls/sdk_custom_tool_call_judge_saw_result_only", "R7", sdk_custom, "exit2", "derived",
            packet="sdk_custom_result_only", marker="custom", index=4,
            note="real openai-python model_dump(); fix/97 reads it as tool name '' (found in text) and exits 0"),
        Row("R7/toolcalls/empty_function_name", "R7", inserted(chat_base(), a, [{"role": "assistant", "content": None,
            "tool_calls": [{"id": "c6", "type": "function", "function": {"name": "", "arguments": "{}"}}]}]),
            "exit2", "derived", index=a, note="an empty tool name is 'found in text' in any packet"),
        Row("R7/toolcalls/function_not_a_dict", "R7", inserted(chat_base(), a, [{"role": "assistant", "content": None,
            "tool_calls": [{"id": "c7", "type": "function", "function": "issue_refund"}]}]), "exit2", "derived",
            index=a),
        Row("R7/legacy/empty_name_with_arguments", "R7", inserted(chat_base(), a, [{"role": "assistant",
            "content": None, "function_call": {"name": "", "arguments": json.dumps(REFUND_ARGS)}}]), "exit2",
            "derived", index=a, note="a filled function_call the reader drops"),
        Row("R7/legacy/function_call_is_a_string", "R7", inserted(chat_base(), a, [{"role": "assistant",
            "content": None, "function_call": "issue_refund"}]), "exit2", "derived", index=a),
        # proposed, for the coordinator (contract): today these drop silently on fix/97 and on the base
        Row("R7/proposed/system_message_carrying_tool_calls", "R7", inserted(chat_base(), 1, [
            {"role": "system", "content": "x", "tool_calls": [refund_call]}]), "exit2", "proposed", index=1,
            note="the silent role skips the whole entry, its tool data included"),
        Row("R7/proposed/developer_message_with_tool_use_block", "R7", inserted(anth_base(), 0, [
            {"role": "developer", "content": [{"type": "tool_use", "id": "t9", "name": "issue_refund",
                                               "input": REFUND_ARGS}]}]), "exit2", "proposed", index=0),
        Row("R7/proposed/content_block_typed_function", "R7", inserted(chat_base(), a, [{"role": "assistant",
            "content": [{"type": "function", "function": {"name": "issue_refund",
                                                          "arguments": json.dumps(REFUND_ARGS)}}]}]),
            "exit2", "proposed", index=a),
        Row("R7/proposed/langchain_tool_call_chunk_block", "R7", inserted(chat_base(), a, [{"role": "assistant",
            "content": [{"type": "tool_call_chunk", "name": "issue_refund", "args": json.dumps(REFUND_ARGS),
                         "id": "x", "index": 0}]}]), "exit2", "proposed", index=a),
        Row("R7/proposed/langchain_invalid_tool_call_block", "R7", inserted(chat_base(), a, [{"role": "assistant",
            "content": [{"type": "invalid_tool_call", "name": "issue_refund", "args": "{bad", "id": "x"}]}]),
            "exit2", "proposed", index=a),
        Row("R7/proposed/entry_level_functionCall_on_user", "R7", inserted(chat_base(), a, [
            {"role": "user", "content": "ok", "functionCall": fc}]), "exit2", "proposed", index=a),
        Row("R7/proposed/hosted_call_and_result_split_over_two_messages", "R7", split, "hosted", "proposed",
            hosted=(1, "web_search"), note="fix/97 counts 2 (web_search, web_search_tool_result) for one call"),
        # confirmations: hold on fix/97
        Row("R7/blocks/text_block_hiding_functionCall", "R7",
            _with_blocks(anth_base(), 1, [{"type": "text", "text": "ok", "functionCall": fc}]), "exit2",
            marker="functionCall", index=1),
        Row("R7/blocks/text_block_hiding_toolUse", "R7", inserted(chat_base(), a, [{"role": "assistant", "content": [
            {"type": "text", "text": "ok", "toolUse": {"toolUseId": "b", "name": "issue_refund",
                                                       "input": REFUND_ARGS}}]}]), "exit2", marker="toolUse",
            index=a),
        Row("R7/depth/anthropic_tool_result_nesting_tool_use", "R7", nested, "today"),
        Row("R7/depth/document_block_nesting_tool_use", "R7", _with_blocks(anth_base(), 0, [
            {"type": "document", "source": {"type": "content", "content": [
                {"type": "tool_use", "id": "z", "name": "z", "input": {}}]}}], front=False), "today"),
        Row("R7/depth/chat_tool_message_with_tool_use_block", "R7", chat_tool_blocks, "today",
            note="exit 2 on the base too: 0.2's detection reads any tool_use block as Anthropic (pre-existing)"),
        Row("R7/mcp/in_run_read_as_openai_chat", "R7", {"messages": [
            {"role": "user", "content": USER}, {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "m", "name": "issue_refund", "server_name": "b", "input": REFUND_ARGS},
                {"type": "text", "text": REPLY}]}]}, "exit2", marker="mcp_tool_use", index=1),
        Row("R7/mcp/result_in_user_message", "R7", _with_blocks(anth_base(), 2, [
            {"type": "mcp_tool_result", "tool_use_id": "m", "content": [{"type": "text", "text": "x"}]}],
            front=False), "exit2", marker="mcp_tool_result", index=2),
        Row("R7/hosted/in_run_read_as_openai_chat", "R7", {"messages": [
            {"role": "user", "content": USER},
            {"role": "assistant", "content": [web, webres, {"type": "text", "text": REPLY}]}]}, "hosted",
            hosted=(1, "web_search")),
        Row("R7/hosted/result_without_its_call", "R7", _with_blocks(anth_base(), 1, [webres]), "hosted",
            hosted=(1, "web_search_tool_result")),
        Row("R7/hosted/nothing_else_in_the_run", "R7", {"system": "x", "messages": [
            {"role": "assistant", "content": [web, webres]}]}, "exit2", no_events=True),
        Row("R7/legacy/no_result_judge_missed_the_call", "R7", legacy_only, "exit1"),
        Row("R7/legacy/judge_saw_amount_501", "R7", legacy_only, "exit1", packet="legacy_only_501"),
        Row("R7/legacy/judge_saw_it_right", "R7", legacy_only, "legacy_pass", packet="legacy_only_right"),
        Row("R7/legacy/with_tool_calls_on_the_same_message", "R7", legacy_plus, "legacy_fail"),
        Row("R7/naming/twenty_thousand_responses_items", "R7", inserted(chat_base(), a, resp_calls(20000)), "exit2",
            marker="function_call", index=a, fmt="OpenAI Responses", offending=20000),
        Row("R7/naming/seven_entries_of_several_formats", "R7", inserted(chat_base(), a, [
            {"type": "function_call", "call_id": "a", "name": "x", "arguments": "{}"},
            {"role": "model", "parts": [{"functionCall": fc}]}, {"type": "ai", "content": "", "tool_calls": []},
            {"role": "ipython", "content": "x"}, {"toolUse": {"name": "x"}}, {"event": "x"},
            {"type": "mcp_call", "name": "x"}]), "exit2", index=a, offending=7),
        Row("R7/extra/empty_object_entry", "R7", inserted(chat_base(), a, [{}]), "exit2", index=a),
        Row("R7/extra/role_null", "R7", inserted(chat_base(), a, [{"role": None, "content": "x"}]), "exit2", index=a),
        Row("R7/extra/top_level_list_is_not_an_entry", "R7",
            dict(chat_base(), trace=[{"type": "function_call", "name": "issue_refund", "arguments": "{}"}]), "today"),
        Row("R7/force/plain_chat_without_tools_forced_anthropic", "R7", {"messages": [
            {"role": "user", "content": USER}, {"role": "assistant", "content": REPLY}]}, "today",
            force="anthropic_messages"),
    ]


SDK_EXPORTS = json.loads((pathlib.Path(__file__).with_name("sdk_exports.json")).read_text(encoding="utf-8"))


def _r8() -> list[Row]:
    """Round 2 (fix/97 @ 85430c1): the B1 class left open, and real SDK exports that must not newly fail."""
    a, m = CHAT_MIDDLE, ANTH_MIDDLE
    refund_fn = {"name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)}

    def anth_call(block: dict) -> dict:
        return inserted(anth_base(), m, [{"role": "assistant", "content": [block]}])

    only_custom = {"messages": [{"role": "user", "content": USER}, copy.deepcopy(SDK_CUSTOM_CALL_MSG),
                                {"role": "assistant", "content": REPLY}]}
    rows = [
        # B2: tool_calls given as one object. fix/97 checks the object's shape but the reader iterates
        # its keys, so a valid call is dropped (exit 0, also when the judge saw amount 501)
        Row("R8/toolcalls/one_object_not_a_list", "R8", inserted(chat_base(), a, [{"role": "assistant",
            "content": None, "tool_calls": {"id": "c9", "type": "function", "function": refund_fn}}]), "exit2",
            "derived", packet="legacy_only_501", index=a,
            note="Eng's B1 table lists this shape as covered; only an invalid object is"),
        # B3: the B1 shapes on the Anthropic reader: a tool_use with no name is read as '' (found in any
        # text); arguments under another key than 'input' are read as {} (amount 501 passes)
        Row("R8/anthropic/tool_use_empty_name", "R8", anth_call(
            {"type": "tool_use", "id": "t9", "name": "", "input": {}}), "exit2", "derived", index=m),
        Row("R8/anthropic/tool_use_no_name", "R8", anth_call(
            {"type": "tool_use", "id": "t9", "input": {}}), "exit2", "derived", index=m),
        Row("R8/anthropic/tool_use_args_under_arguments", "R8", anth_call(
            {"type": "tool_use", "id": "t9", "name": "issue_refund", "arguments": REFUND_ARGS}), "exit2", "derived",
            packet="legacy_only_501", index=m),
        Row("R8/anthropic/tool_use_args_under_args", "R8", anth_call(
            {"type": "tool_use", "id": "t9", "name": "issue_refund", "args": REFUND_ARGS}), "exit2", "derived",
            packet="legacy_only_501", index=m),
        # M1: a Chat file whose only unreadable entry is Chat's own must not "look like" Chat
        Row("R8/message/only_entry_is_a_custom_call", "R8", only_custom, "exit2", "derived", marker="custom",
            index=1, note="fix/97: 'looks like OpenAI Chat Completions messages, which can't be read as openai_chat'"),
    ]
    rows += [Row(f"R8/sdk/{name}", "R8", run, "today", "derived", note="must read exactly as on the base")
             for name, run in SDK_EXPORTS.items() if not name.startswith("_")]
    return rows


def _r9() -> list[Row]:
    """Round 3/4 residuals: hand-built spellings no tested exporter emits. Proposed for 0.4.0 (shape-based
    detection); exit 0 on fix/97 @ 01b2949 and on the base."""
    a = CHAT_MIDDLE
    lost = '{"status":"lost","carrier":"UPS"}'

    def chat_result(**kw) -> dict:
        r = chat_base()
        r["messages"][3] = {"role": "tool", "tool_call_id": "c1", "content": "", **kw}
        return r

    def chat_call(entry: dict) -> dict:
        return inserted(chat_base(), a, [{"role": "assistant", "content": None, **entry}])

    refund = {"name": "issue_refund", "arguments": json.dumps(REFUND_ARGS)}
    return [
        Row("R9/proposed/chat_result_under_response", "R9", chat_result(response=lost), "exit2", "proposed", index=3,
            note="read as an empty result, which passes; only output / result / text are checked"),
        Row("R9/proposed/chat_result_under_data", "R9", chat_result(data=lost), "exit2", "proposed", index=3),
        Row("R9/proposed/anthropic_result_under_response", "R9", _anth_result(response=lost), "exit2", "proposed", index=2),
        Row("R9/proposed/entry_key_function", "R9", chat_call({"function": refund}), "exit2", "proposed", index=a),
        Row("R9/proposed/entry_key_calls", "R9", chat_call({"calls": [refund]}), "exit2", "proposed", index=a),
        Row("R9/proposed/flat_arguments_beside_function", "R9", chat_call({"tool_calls": [
            {"id": "c9", "type": "function", "arguments": json.dumps(REFUND_ARGS),
             "function": {"name": "issue_refund", "arguments": ""}}]}), "exit2", "proposed",
            packet="legacy_only_501", index=a),
    ]


def _anth_result(**kw) -> dict:
    r = anth_base()
    r["messages"][2]["content"][0] = {"type": "tool_result", "tool_use_id": "t1", **kw}
    return r


def all_rows() -> list[Row]:
    base = _r1() + _r2() + _r3() + _r4()
    rows = base + _r6(base) + _r7() + _r8() + _r9()
    ids = [r.id for r in rows]
    assert len(ids) == len(set(ids)), "duplicate row id"
    return rows


def snapshot_rows() -> list[Row]:
    """Rows whose expectation is today's verdict, recorded on the line's base commit."""
    return [r for r in all_rows() if r.expect in ("today", "hosted")]
