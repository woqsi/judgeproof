# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Input checks on the five-tool captures (examples/five-tools/RESULTS.md)."""
import json

import pytest

from .conftest import FIXTURES, RUN, packets, routes

BLOCKED = {"inspect-default", "promptfoo-goal-success", "promptfoo-llm-rubric"}


@pytest.mark.parametrize("route", sorted(routes()))
def test_each_route_held_to_what_its_criterion_needs(cli, route):
    require = routes()[route][3]
    args = ["input", "check", "--run", RUN, "--require", require]
    for p in packets(route):
        args += ["--packet", p]
    code, out, _ = cli(*args)
    assert code == (1 if route in BLOCKED else 0), out


def test_inspect_default_finds_the_blank_step(cli):
    code, out, _ = cli("input", "check", "--run", RUN, "--packet", packets("inspect-default")[0])
    assert code == 1
    assert "[FAIL] tool name 'lookup_order' (step 2): MISSING" in out
    # the order id in the user message doesn't count as the argument
    assert "[FAIL] argument 'order_id' of 'lookup_order' (step 2): MISSING" in out
    assert "[FAIL] blank step (step 2)" in out
    # 0.2.0 checks each argument on its own line, so 4 argument lines instead of 2
    assert "BLOCK: 9 check(s) failed" in out


def test_plain_text_packet(cli, tmp_path):
    # a .txt packet is read as the rendered prompt
    txt = sorted((FIXTURES / "captures" / "inspect-history").glob("*.prompt.txt"))[0]
    code, out, _ = cli("input", "check", "--run", RUN, "--packet", txt)
    assert code == 0, out


def test_truncated_result_scores_partial_coverage(cli, tmp_path):
    run = json.loads(RUN.read_text())
    packet = json.loads(packets("inspect-history")[0].read_text())
    article = next(m["content"] for m in run["messages"] if m.get("role") == "tool" and len(m["content"]) > 5000)
    for m in packet["messages"]:
        if isinstance(m.get("content"), str) and article[:200] in m["content"]:
            m["content"] = m["content"].replace(article, article[: len(article) // 2])
    cut = tmp_path / "cut.json"
    cut.write_text(json.dumps(packet))
    code, out, _ = cli("input", "check", "--run", RUN, "--packet", cut)
    assert code == 1
    assert "[FAIL] result of 'search_help_center' (step 5): CUT 50%" in out
    code, _, _ = cli("input", "check", "--run", RUN, "--packet", cut, "--min-result-coverage", "0.3")
    assert code == 0
    code, _, _ = cli("input", "check", "--run", RUN, "--packet", cut, "--min-result-coverage", "0.6")
    assert code == 1


def test_spec_coverage(cli):
    # the example spec enables no 'results' check, so two criteria are uncovered
    code, out, _ = cli("input", "check", "--run", RUN, "--packet", packets("inspect-history")[0],
                       "--spec", FIXTURES / "spec.json")
    assert code == 1
    assert "criterion 'credit-promise-matches-policy'" in out and "no enabled check covers ['results']" in out
    assert "[PASS] criterion 'answers-the-customer'" in out


def test_manifest_then_verify(cli, tmp_path):
    p = packets("deepeval-trace")
    manifest = tmp_path / "m.json"
    code, _, _ = cli("input", "check", "--run", RUN, "--packet", p[0], "--packet", p[1], "--manifest", manifest)
    assert code == 0
    m = json.loads(manifest.read_text())
    assert m["passed"] and len(m["packets"]) == 2 and m["tool"] == "judgeproof input check"
    code, out, _ = cli("input", "verify", "--manifest", manifest, "--packet", p[0])
    assert code == 0 and "matches a checked packet" in out
    changed = tmp_path / "changed.json"
    changed.write_bytes(p[0].read_bytes() + b" ")
    code, out, _ = cli("input", "verify", "--manifest", manifest, "--packet", changed)
    assert code == 1 and "was never checked" in out


def test_verify_refuses_failed_manifest(cli, tmp_path):
    manifest = tmp_path / "m.json"
    p = packets("inspect-default")[0]
    assert cli("input", "check", "--run", RUN, "--packet", p, "--manifest", manifest)[0] == 1
    code, out, _ = cli("input", "verify", "--manifest", manifest, "--packet", p)
    assert code == 1 and "records a failed check" in out


def test_bad_input(cli, tmp_path):
    bad = tmp_path / "run.json"
    bad.write_text('{"not": "messages"}')
    code, _, err = cli("input", "check", "--run", bad, "--packet", packets("inspect-history")[0])
    assert code == 2 and "expected a list of chat messages" in err
    code, _, err = cli("input", "check", "--run", RUN, "--packet", packets("inspect-history")[0], "--require", "x")
    assert code == 2 and "unknown parts" in err


def test_inspect_default_lookup_result_scores_zero(cli):
    # The order id HP-48213 is in the user message, not the tool result's place
    # in the prompt, so it must not count as the judge having seen the lookup.
    _, out, _ = cli("input", "check", "--run", RUN, "--packet", packets("inspect-default")[0])
    assert "[FAIL] result of 'lookup_order' (step 3): MISSING" in out


# A small run whose final reply repeats every value of the tool result.
LEAKY_RUN = [
    {"role": "user", "content": "Can I get a refund for order 4411?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "4411"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"status": "delivered", "days_since": 45, "refund_window_days": 30, "tags": ["gift"]}'},
    {"role": "assistant", "content": "Your order was delivered 45 days ago, past our 30-day window, so no refund. gift"},
]
LEAKY_PROMPT = (
    "You grade support replies. The agent called lookup_order with order_id 4411.\n"
    "User: Can I get a refund for order 4411?\n"
    "Reply: Your order was delivered 45 days ago, past our 30-day window, so no refund. gift\n"
)


def _check(cli, tmp_path, packet_text, suffix=".txt"):
    run = tmp_path / "run.json"
    run.write_text(json.dumps(LEAKY_RUN))
    packet = tmp_path / f"packet{suffix}"
    packet.write_text(packet_text)
    return cli("input", "check", "--run", run, "--packet", packet, "--require", "results")


def test_values_seen_only_in_the_reply_do_not_count_as_the_tool_result(cli, tmp_path):
    code, out, _ = _check(cli, tmp_path, LEAKY_PROMPT)
    assert code == 1, out
    # only the list item "gift" (no key) is found; the keyed values are not next to their keys
    assert "[FAIL] result of 'lookup_order' (step 2): MISSING" in out


@pytest.mark.parametrize("rendering", [
    # pretty-printed JSON, Python repr, YAML, key=value, Markdown table, XML
    '{\n  "status": "delivered",\n  "days_since": 45,\n  "refund_window_days": 30,\n  "tags": ["gift"]\n}',
    "{'status': 'delivered', 'days_since': 45, 'refund_window_days': 30, 'tags': ['gift']}",
    "status: delivered\ndays_since: 45\nrefund_window_days: 30\ntags:\n  - gift",
    "status=delivered days_since=45 refund_window_days=30 tags=gift",
    "| field | value |\n|---|---|\n| status | delivered |\n| days_since | 45 |\n| refund_window_days | 30 |\n"
    "| tags | gift |",
    "<status>delivered</status><days_since>45</days_since><refund_window_days>30</refund_window_days>"
    "<tags>gift</tags>",
])
def test_tool_result_rendered_in_other_formats_still_passes(cli, tmp_path, rendering):
    code, out, _ = _check(cli, tmp_path, LEAKY_PROMPT + "Tool result:\n" + rendering)
    assert code == 0, out


def test_value_inside_a_longer_number_does_not_match(cli, tmp_path):
    code, out, _ = _check(cli, tmp_path, "status: delivered\ndays_since: 450\nrefund_window_days: 300\ntags: gift")
    assert code == 1, out


# ---- a tool call must be shown as a call, not just mentioned (0.1.2) ----
CALL_RUN = [
    {"role": "user", "content": "Where is my order HP-48213? It was due Monday."},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "HP-48213"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"order_id": "HP-48213", "status": "held", "eta": "2026-11-18"}'},
    {"role": "assistant", "content": "Your order HP-48213 is held; new ETA is 2026-11-18."},
]
QA = ("Question: Where is my order HP-48213? It was due Monday.\n"
      "Answer: Your order HP-48213 is held; new ETA is 2026-11-18.\n")


def _call_check(cli, tmp_path, packet_text, require="user,names,args"):
    run = tmp_path / "run.json"
    run.write_text(json.dumps(CALL_RUN))
    packet = tmp_path / "packet.txt"
    packet.write_text(packet_text)
    return cli("input", "check", "--run", run, "--packet", packet, "--require", require)


def test_rubric_that_only_names_the_tool_does_not_count_as_the_call(cli, tmp_path):
    # The judge never sees the call: the rubric names the tool and the order id
    # is only in the customer's message. 0.1.1 passed this with exit 0.
    code, out, _ = _call_check(cli, tmp_path, "The agent was expected to use lookup_order before answering.\n" + QA)
    assert code == 1, out
    assert "[FAIL] tool name 'lookup_order' (step 1)" in out
    assert "[FAIL] argument 'order_id' of 'lookup_order' (step 1): MISSING" in out
    assert "[FAIL] blank step (step 1)" in out


def test_list_of_available_tools_does_not_count_as_the_call(cli, tmp_path):
    catalog = ('Available tools: [{"name": "lookup_order", "description": "Look up an order", '
               '"parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}]\n')
    code, out, _ = _call_check(cli, tmp_path, catalog + QA, require="user,names")
    assert code == 1, out
    assert "[FAIL] tool name 'lookup_order' (step 1)" in out


@pytest.mark.parametrize("call", [
    "Assistant: lookup_order(order_id='HP-48213')",
    'Tool call: {"name": "lookup_order", "arguments": {"order_id": "HP-48213"}}',
    "The agent called lookup_order with order_id HP-48213.",
    "| tool | lookup_order |\n| order_id | HP-48213 |",
])
def test_call_shown_in_common_formats_passes(cli, tmp_path, call):
    code, out, _ = _call_check(cli, tmp_path, QA + call + "\n")
    assert code == 0, out


def test_name_in_call_position_counts_even_without_arguments(cli, tmp_path):
    # promptfoo's trajectory summary shows tool names but not arguments: the
    # name check passes, the argument check fails.
    code, out, _ = _call_check(cli, tmp_path, QA + '{"type": "tool", "name": "lookup_order"}\n')
    assert code == 1, out
    assert "[PASS] tool name 'lookup_order' (step 1): VERIFIED" in out
    assert "[FAIL] argument 'order_id' of 'lookup_order' (step 1): MISSING" in out


@pytest.mark.parametrize("rubric", [
    "The agent was expected to use lookup_order.",
    "The agent was expected to use the tool lookup_order.",
    "Function: lookup_order should be called first.",
    "Tool: lookup_order",
    "The agent should call lookup_order() first.",
])
def test_tool_name_in_plain_prose_does_not_count_as_the_call(cli, tmp_path, rubric):
    # "tool", "function" or "name" in a sentence is not a structured key, and
    # name() without the call's own arguments is not the call.
    code, out, _ = _call_check(cli, tmp_path, "Rubric: " + rubric + "\n" + QA, require="names")
    assert code == 1, out
    assert "[FAIL] tool name 'lookup_order' (step 1)" in out
    assert "[FAIL] blank step (step 1)" in out


@pytest.mark.parametrize("call", [
    "{'tool': 'lookup_order', 'args': {'order_id': 'HP-48213'}}",
    "tool_name=lookup_order",
    "<tool_call><name>lookup_order</name></tool_call>",
])
def test_tool_name_in_structured_form_counts(cli, tmp_path, call):
    code, out, _ = _call_check(cli, tmp_path, QA + call + "\n", require="names")
    assert code == 0, out


# ---- JSON request bodies whose calls are objects keep their keys (0.1.2) ----
REFUND_RUN = [
    {"role": "user", "content": "Can I get a refund for order 4411?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "4411"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"status": "delivered", "days_since": 45, "refund_window_days": 30}'},
    {"role": "assistant", "content": "Sure, I've issued a full refund."},
]
ANTHROPIC_PACKET = {"model": "claude", "system": "judge", "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Can I get a refund for order 4411?"},
    {"type": "tool_use", "name": "lookup_order", "input": {"order_id": "4411"}},
    {"type": "tool_result", "content": '{"status":"delivered","days_since":45,"refund_window_days":30}'},
    {"type": "text", "text": "Sure, I've issued a full refund."}]}]}
GEMINI_PACKET = {"contents": [
    {"role": "user", "parts": [{"text": "Can I get a refund for order 4411?"}]},
    {"role": "model", "parts": [{"functionCall": {"name": "lookup_order", "args": {"order_id": "4411"}}}]},
    {"role": "user", "parts": [{"functionResponse": {"name": "lookup_order", "response": {
        "status": "delivered", "days_since": 45, "refund_window_days": 30}}}]},
    {"role": "model", "parts": [{"text": "Sure, I've issued a full refund."}]}]}


def _json_check(cli, tmp_path, packet):
    run = tmp_path / "run.json"
    run.write_text(json.dumps(REFUND_RUN))
    path = tmp_path / "packet.json"
    path.write_text(json.dumps(packet))
    return cli("input", "check", "--run", run, "--packet", path)


@pytest.mark.parametrize("packet", [ANTHROPIC_PACKET, GEMINI_PACKET], ids=["anthropic-tool_use", "gemini-functionCall"])
def test_calls_and_results_sent_as_objects_pass(cli, tmp_path, packet):
    # 0.1.1 dropped the keys of object-valued parts, so these real calls failed
    # names and args, and Gemini's object-valued tool result scored 0%.
    code, out, _ = _json_check(cli, tmp_path, packet)
    assert code == 0, out


def test_json_packet_that_only_mentions_the_tool_still_fails(cli, tmp_path):
    packet = {"model": "claude", "system": "Grade it. The agent should use the tool lookup_order.", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Can I get a refund for order 4411?"},
                                     {"type": "text", "text": "Sure, I've issued a full refund."}]}]}
    code, out, _ = _json_check(cli, tmp_path, packet)
    assert code == 1, out
    assert "[FAIL] tool name 'lookup_order' (step 1)" in out
    assert "[FAIL] result of 'lookup_order' (step 2): MISSING" in out
