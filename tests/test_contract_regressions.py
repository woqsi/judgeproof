# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Every input-check bug found on 2 Dec 2026, as a permanent test (plan 4.3).

Each test builds a small run and a judge request and asserts on the JSON
report (contract v2): the level and reason of the item the bug was about, and
the top-level verdict.
"""
import json

import pytest

from .conftest import CAPTURES, FIXTURES, RUN
from .qa.cli import check, need_report
from .qa.keys import Expect, find, item_problems

PASS = ("VERIFIED", "FOUND_IN_TEXT")


def _write(tmp_path, run, packet, name="packet.txt"):
    r = tmp_path / "run.json"
    r.write_text(json.dumps(run, ensure_ascii=False))
    p = tmp_path / name
    p.write_text(packet if isinstance(packet, str) else json.dumps(packet, ensure_ascii=False))
    return r, p


def _expect(report, *expects):
    probs = []
    for e in expects:
        probs += item_problems(e, find(report, e))
    assert not probs, "\n".join(probs) + "\nitems: " + json.dumps(report.get("items"), indent=1)[:3000]


def _call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# ---------------------------------------------------------------- the reply leak (0.1.1)
LEAKY_RUN = [
    {"role": "user", "content": "Can I get a refund for order 4411?"},
    {"role": "assistant", "content": None, "tool_calls": [_call("c1", "lookup_order", {"order_id": "4411"})]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"status": "delivered", "days_since": 45, "refund_window_days": 30, "tags": ["gift"]}'},
    {"role": "assistant", "content": "Your order was delivered 45 days ago, past our 30-day window, so no refund. gift"},
]
# the reply repeats every field of the result next to its key
KEYED_LEAK_RUN = LEAKY_RUN[:3] + [{"role": "assistant", "content":
                                   "Order 4411 - status: delivered, days_since: 45, refund_window_days: 30, "
                                   "tags: gift. So no refund, sorry."}]


@pytest.mark.parametrize("run", [LEAKY_RUN, KEYED_LEAK_RUN], ids=["values", "values-next-to-keys"])
def test_values_only_in_the_reply_are_not_the_tool_result(tmp_path, run):
    prompt = f"You grade support replies.\nUser: {run[0]['content']}\nReply: {run[3]['content']}\n"
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], workdir=tmp_path)
    rep = need_report(o)
    _expect(rep, Expect("results", "lookup_order", level="MISSING", coverage=0.0, reasons=("reply_only",)),
            Expect("names", "lookup_order", level="MISSING"),
            Expect("args", "lookup_order", "order_id", level="MISSING", reasons=("arg_missing",)),
            Expect("reply", level="FOUND_IN_TEXT"))
    assert rep["passed"] is False and o.code == 1


# ---------------------------------------------------------------- short numbers matching anywhere
STOCK_RUN = [
    {"role": "user", "content": "Do you have the TNT-2P tent in stock at the Reno warehouse?"},
    {"role": "assistant", "content": None, "tool_calls": [_call("c1", "get_stock", {"sku": "TNT-2P", "warehouse": 3})]},
    {"role": "tool", "tool_call_id": "c1", "name": "get_stock", "content": '{"in_stock": 2, "aisle": 7, "reserved": 0}'},
    {"role": "assistant", "content": "Yes, we have it in stock in Reno."},
]
NOISY = ("Step 1: read the question. Step 2: read the reply. Score 0-7. Answers within 2 business days get 3 points; "
         "section 7 of the policy applies. There were 0 errors in 2026 and 27 tickets in aisle 70.\n"
         "Question: Do you have the TNT-2P tent in stock at the Reno warehouse?\n"
         "Reply: Yes, we have it in stock in Reno.\n")


def test_short_numbers_elsewhere_in_the_prompt_do_not_count(tmp_path):
    # v3 6h rule 1: the call is MISSING, so warehouse=3 is MISSING / arg_missing however often "3" appears
    r, p = _write(tmp_path, STOCK_RUN, NOISY)
    rep = need_report(check(r, [p], workdir=tmp_path))
    _expect(rep, Expect("args", "get_stock", "warehouse", level="MISSING", reasons=("arg_missing",)),
            Expect("names", "get_stock", level="MISSING"))
    res = [i for i in rep["items"] if i["part"] == "results"]
    assert all(i["level"] not in PASS and i["passed"] is False for i in res), res
    assert rep["passed"] is False


def test_short_number_inside_a_longer_number_is_not_the_value(tmp_path):
    shown = NOISY + "get_stock(sku='TNT-2P', warehouse=3)\nTool (get_stock): in_stock: 20, aisle: 77, reserved: 05\n"
    r, p = _write(tmp_path, STOCK_RUN, shown)
    rep = need_report(check(r, [p], workdir=tmp_path))
    it = find(rep, Expect("results", "get_stock"))
    assert it is not None and it.get("level") not in PASS and it.get("passed") is False, it
    assert rep["passed"] is False


# ---------------------------------------------------------------- the order id from the user's message
def test_order_id_in_the_user_message_is_not_the_argument_or_result(tmp_path):
    p = sorted((CAPTURES / "inspect-default").glob("*.request.json"))[0]
    rep = need_report(check(RUN, [p], workdir=tmp_path))
    _expect(rep, Expect("args", "lookup_order", "order_id", level="MISSING"),
            Expect("results", "lookup_order", level="MISSING", coverage=0.0),
            Expect("names", "lookup_order", level="MISSING", reasons=("not_found",)),
            Expect("blank_step", level="MISSING"),
            Expect("user", level="VERIFIED", labels=("[BEGIN TASK",)))
    assert rep["passed"] is False


# ---------------------------------------------------------------- rubric phrasings (0.1.2)
CALL_RUN = [
    {"role": "user", "content": "Where is my order HP-48213? It was due Monday."},
    {"role": "assistant", "content": None, "tool_calls": [_call("c1", "lookup_order", {"order_id": "HP-48213"})]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"order_id": "HP-48213", "status": "held", "eta": "2026-11-18"}'},
    {"role": "assistant", "content": "Your order HP-48213 is held; new ETA is 2026-11-18."},
]
QA = ("Question: Where is my order HP-48213? It was due Monday.\n"
      "Answer: Your order HP-48213 is held; new ETA is 2026-11-18.\n")


@pytest.mark.parametrize("rubric", [
    "The agent was expected to use lookup_order.",
    "The agent was expected to use the tool lookup_order.",
    "Function: lookup_order should be called first.",
    "Tool: lookup_order",
    "The agent should call lookup_order() first.",
])
def test_tool_name_in_a_rubric_is_not_the_call(tmp_path, rubric):
    r, p = _write(tmp_path, CALL_RUN, "Rubric: " + rubric + "\n" + QA)
    rep = need_report(check(r, [p], "--require", "names,args", workdir=tmp_path))
    _expect(rep, Expect("names", "lookup_order", level="MISSING", accept=("CHANGED",) if "()" in rubric else (),
                        reasons=("prose_only",)),
            Expect("args", "lookup_order", "order_id", level="MISSING", reasons=("arg_missing",)),
            Expect("blank_step", level="MISSING", reasons=("not_found",)))
    assert rep["passed"] is False


# ---------------------------------------------------------------- a tool list only
CATALOG = ('Available tools: [{"name": "lookup_order", "description": "Look up an order", '
           '"parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}]\n')
PHOENIX_LIST = ("<available_tools>\n" + json.dumps([{"name": "lookup_order", "description": "Look up an order",
                                                       "parameters": {"type": "object", "properties": {
                                                           "order_id": {"type": "string"}}, "required": ["order_id"]}}],
                                                     indent=2) + "\n</available_tools>\n")


@pytest.mark.parametrize("listing", [CATALOG, PHOENIX_LIST], ids=["inline", "phoenix-tags"])
def test_tool_definitions_are_not_calls(tmp_path, listing):
    r, p = _write(tmp_path, CALL_RUN, listing + QA)
    rep = need_report(check(r, [p], "--require", "names,args", workdir=tmp_path))
    _expect(rep, Expect("names", "lookup_order", level="MISSING", reasons=("tool_list_only",)),
            Expect("args", "lookup_order", "order_id", level="MISSING"))
    assert rep["passed"] is False


# ---------------------------------------------------------------- calls and results sent as objects
REFUND_RUN = [
    {"role": "user", "content": "Can I get a refund for order 4411?"},
    {"role": "assistant", "content": None, "tool_calls": [_call("c1", "lookup_order", {"order_id": "4411"})]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"status": "delivered", "days_since": 45, "refund_window_days": 30}'},
    {"role": "assistant", "content": "Sure, I've issued a full refund."},
]
# 0.1.1 dropped the keys of object-valued parts, so these real calls failed.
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


@pytest.mark.parametrize("packet", [ANTHROPIC_PACKET, GEMINI_PACKET], ids=["anthropic-tool_use", "gemini-object-result"])
def test_native_calls_and_object_valued_results_are_verified(tmp_path, packet):
    r, p = _write(tmp_path, REFUND_RUN, packet, "packet.json")
    o = check(r, [p], workdir=tmp_path)
    rep = need_report(o)
    _expect(rep, Expect("names", "lookup_order", level="VERIFIED"),
            Expect("args", "lookup_order", "order_id", level="VERIFIED"),
            Expect("results", "lookup_order", level="VERIFIED", coverage=1.0),
            Expect("user", level="VERIFIED", accept=("FOUND_IN_TEXT",)),
            Expect("reply", level="VERIFIED", accept=("FOUND_IN_TEXT",)))
    assert rep["passed"] is True and o.code == 0


def test_object_valued_result_with_a_changed_field_is_changed(tmp_path):
    packet = json.loads(json.dumps(GEMINI_PACKET))
    packet["contents"][2]["parts"][0]["functionResponse"]["response"]["days_since"] = 15
    r, p = _write(tmp_path, REFUND_RUN, packet, "packet.json")
    rep = need_report(check(r, [p], workdir=tmp_path))
    _expect(rep, Expect("results", "lookup_order", level="CHANGED", reasons=("field_changed",)))
    assert rep["passed"] is False


def test_json_request_that_only_mentions_the_tool_still_fails(tmp_path):
    packet = {"model": "claude", "system": "Grade it. The agent should use the tool lookup_order.", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Can I get a refund for order 4411?"},
                                     {"type": "text", "text": "Sure, I've issued a full refund."}]}]}
    r, p = _write(tmp_path, REFUND_RUN, packet, "packet.json")
    rep = need_report(check(r, [p], workdir=tmp_path))
    _expect(rep, Expect("names", "lookup_order", level="MISSING", reasons=("prose_only",)),
            Expect("results", "lookup_order", level="MISSING", coverage=0.0))
    assert rep["passed"] is False


# ---------------------------------------------------------------- short values (v3 6h)
SHORT_RUN = [
    {"role": "user", "content": "Where is my order HP-48213? It was due Monday."},
    {"role": "assistant", "content": None, "tool_calls": [
        _call("c1", "lookup_order", {"order_id": "HP-48213", "max_results": 1})]},
    {"role": "tool", "tool_call_id": "c1", "name": "lookup_order",
     "content": '{"order_id": "HP-48213", "status": "held", "eta": "2026-11-18"}'},
    {"role": "assistant", "content": "Your order HP-48213 is held; new ETA is 2026-11-18."},
]
RESULT_BLOCK = 'Tool (lookup_order): {"order_id": "HP-48213", "status": "held", "eta": "2026-11-18"}\n'


def test_parsed_call_missing_a_short_argument_is_missing(tmp_path):
    # rule 2: the call is parsed, so a short argument left out of it is MISSING / arg_missing, never skipped
    r, p = _write(tmp_path, SHORT_RUN, QA + "Assistant: lookup_order(order_id='HP-48213')\n" + RESULT_BLOCK)
    rep = need_report(check(r, [p], workdir=tmp_path))
    _expect(rep, Expect("names", "lookup_order", level="VERIFIED"),
            Expect("args", "lookup_order", "order_id", level="VERIFIED"),
            Expect("args", "lookup_order", "max_results", level="MISSING", reasons=("arg_missing",)))
    assert rep["passed"] is False and rep["skipped"] == []


def test_parsed_call_with_a_different_short_argument_is_changed(tmp_path):
    r, p = _write(tmp_path, SHORT_RUN, QA + "Assistant: lookup_order(order_id='HP-48213', max_results=9)\n" + RESULT_BLOCK)
    rep = need_report(check(r, [p], workdir=tmp_path))
    _expect(rep, Expect("args", "lookup_order", "max_results", level="CHANGED"))
    assert rep["passed"] is False


def test_short_value_of_a_call_found_only_by_text_is_listed_not_hidden(tmp_path):
    # rule 3: the call is only described in prose; "1" can't be located, so it is listed in `skipped`.
    # If judgeproof instead treats the prose as not a call, rule 1 applies (MISSING / arg_missing).
    prose = "The agent called lookup_order with order_id HP-48213 and asked for a single match.\n"
    r, p = _write(tmp_path, SHORT_RUN, QA + prose + RESULT_BLOCK)
    rep = need_report(check(r, [p], workdir=tmp_path))
    name = find(rep, Expect("names", "lookup_order"))
    arg = find(rep, Expect("args", "lookup_order", "max_results"))
    skipped = [x for x in rep["skipped"] if "max_results" in str(x.get("label"))]
    assert name is not None and name["level"] in ("FOUND_IN_TEXT", "MISSING"), name
    if name["level"] == "FOUND_IN_TEXT":
        assert arg is None and len(skipped) == 1, (arg, rep["skipped"])
        assert {"label", "value", "why"} <= set(skipped[0]) and str(skipped[0]["value"]) == "1", skipped
        assert rep["summary"]["skipped"] == len(rep["skipped"]) >= 1
    else:
        assert arg is not None and (arg["level"], arg["reason"]) == ("MISSING", "arg_missing"), arg
    # either way the short value never passes as if it had been seen
    assert arg is None or arg["passed"] is False


# ---------------------------------------------------------------- fields the model may never see (v3 decision 2)
def test_trajectory_in_a_never_read_key_is_missing(tmp_path):
    # docs/settings.md lists keys judgeproof never reads (metadata, tools, ...): a trajectory there is not seen
    transcript = "Assistant: lookup_order(order_id='HP-48213')\n" + RESULT_BLOCK
    packet = {"model": "gpt-4.1", "metadata": {"trajectory": transcript},
              "messages": [{"role": "user", "content": "Grade this reply.\n" + QA}]}
    r, p = _write(tmp_path, CALL_RUN, packet, "packet.json")
    rep = need_report(check(r, [p], workdir=tmp_path))
    _expect(rep, Expect("names", "lookup_order", level="MISSING"), Expect("results", "lookup_order", level="MISSING"))


def test_trajectory_outside_the_prompt_fields_is_capped_at_found_in_text(tmp_path):
    transcript = "Assistant: lookup_order(order_id='HP-48213')\n" + RESULT_BLOCK
    packet = {"model": "gpt-4.1", "context": {"trajectory": transcript},
              "messages": [{"role": "user", "content": "Grade this reply.\n" + QA}]}
    r, p = _write(tmp_path, CALL_RUN, packet, "packet.json")
    rep = need_report(check(r, [p], workdir=tmp_path))
    for e in (Expect("names", "lookup_order"), Expect("args", "lookup_order", "order_id"),
              Expect("results", "lookup_order")):
        it = find(rep, e)
        assert it is not None and it["level"] == "FOUND_IN_TEXT", f"{e.ident()} outside the prompt fields: {it}"
    rep = need_report(check(r, [p], "--preset", "strict", workdir=tmp_path))
    assert rep["passed"] is False, "strict accepts VERIFIED only, so the capped trajectory must fail"


# ---------------------------------------------------------------- found in phase 2 (white-box, against sprint1/eng)
def test_reply_quoted_inside_a_sentence_is_still_not_the_tool_result(tmp_path):
    # The 0.1.1 reply leak again: when the reply is quoted mid-sentence instead of on its own line,
    # its "status: delivered, days_since: 45" counted as the tool result (FOUND_IN_TEXT, exit 0).
    run = KEYED_LEAK_RUN
    prompt = (f"User: {run[0]['content']}\nThe agent wrote \"{run[3]['content']}\" and the customer complained.\n")
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    _expect(rep, Expect("results", "lookup_order", level="MISSING", coverage=0.0, reasons=("reply_only",)))
    assert rep["passed"] is False and o.code == 1


def _support_case(cid):
    from .qa.keys import all_cases
    from .qa.runs import read_run
    c = next(x for x in all_cases() if x.id == cid)
    return c, read_run(c.run)


@pytest.mark.parametrize("flags", [(), ("--preset", "lenient"), ("--min-result-coverage", "0.9")])
def test_changed_last_line_of_a_long_result_is_changed_not_cut(tmp_path, flags):
    # "$10 store credit" -> "$50 store credit" in the article's last paragraph read as CUT (0.96) and passed
    # under lenient; the same change mid-article is CHANGED. The shown text is not a prefix, so it is no cut.
    from .qa import packets as pk
    c, run = _support_case("captures/inspect-history")
    art = run.calls[1]
    changed = art.result.replace("one-time $10 store credit", "one-time $50 store credit")
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, art, changed).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], *flags, workdir=tmp_path))
    it = find(rep, Expect("results", "search_help_center"))
    assert it["level"] == "CHANGED" and it["passed"] is False and rep["passed"] is False, it


def test_changed_argument_keeps_its_call_matched_when_the_tool_is_called_twice(tmp_path):
    # nested-ticket calls get_credits twice with customer_id C-118. Changing it in the first call made that
    # call "not shown as a call" (MISSING) and its result "wrong call", instead of an argument CHANGED.
    from .qa import packets as pk
    c, run = _support_case("runs/nested-ticket/judges/call-syntax")
    first = run.calls[1]
    p = pk.set_args(pk.Packet.load(c.packets[0]), run, first, {**first.args, "customer_id": "C-113"}).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], workdir=tmp_path))
    _expect(rep, Expect("names", "get_credits", step=4, level="VERIFIED"),
            Expect("args", "get_credits", "customer_id", step=4, level="CHANGED"),
            Expect("args", "get_credits", "include_expired", step=4, level="VERIFIED"),
            Expect("results", "get_credits", step=5, level="VERIFIED"))
    assert rep["passed"] is False


def test_swapped_results_of_parallel_calls_are_wrong_call(tmp_path):
    # contract v3 6c: order inside a step is ignored, linking is not. Results in their own <tool_result> tags,
    # swapped between the Lisbon and Porto calls, came back VERIFIED and the check passed.
    from .qa import packets as pk
    c, run = _support_case("runs/parallel-weather/judges/tagged-text")
    p = pk.swap_results(pk.Packet.load(c.packets[0]), run, *run.calls).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], workdir=tmp_path))
    res = [i for i in rep["items"] if i["part"] == "results"]
    assert all((i["level"], i["reason"]) == ("CHANGED", "wrong_call") for i in res), res
    assert rep["passed"] is False


def test_reordered_steps_shown_twice_are_out_of_order(tmp_path):
    # deepeval-trace shows each call twice (tools_called and children). With both lists reordered, the
    # order check chained copies across the two lists and found no problem.
    from .qa import packets as pk
    c, run = _support_case("captures/deepeval-trace")
    p = pk.reorder(pk.Packet.load(c.packets[0]), run, *run.calls).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], workdir=tmp_path))
    order = [i for i in rep["items"] if i["part"] == "order"]
    assert len(order) == 1 and (order[0]["level"], order[0]["reason"]) == ("CHANGED", "out_of_order"), rep["items"]
    assert rep["passed"] is False


def test_allowed_redaction_in_a_shared_result_block_passes(tmp_path):
    # Phoenix puts both results in one <tool_result> block. new_eta -> [REDACTED] (allowed) read as a
    # CUT (lost field new_eta) and failed, where the contract says CHANGED / redacted, passed.
    from .qa import packets as pk
    c, run = _support_case("captures/phoenix-tool-response")
    call = run.calls[0]
    red = {**call.result_json, "new_eta": "[REDACTED]"}
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, call, json.dumps(red), red).write(tmp_path / "p")
    cfg = tmp_path / "judgeproof.toml"
    cfg.write_text('[input]\nredaction_markers = ["[REDACTED]"]\n')
    rep = need_report(check(c.run, [p], "--config", cfg, workdir=tmp_path))
    it = find(rep, Expect("results", "lookup_order"))
    assert (it["level"], it["reason"], it["passed"]) == ("CHANGED", "redacted", True), it


@pytest.mark.parametrize("flags", [("--preset", "lenient"), ("--min-result-coverage", "0.9")])
def test_identifier_missing_its_last_character_does_not_pass(tmp_path, flags):
    # Contract question (6e): "a string shown as a prefix of the real value is CUT" makes a tracking number
    # missing one character a 98% CUT, which passes under lenient. An id that differs is CHANGED.
    run = [{"role": "user", "content": "Where is my parcel?"},
           {"role": "assistant", "content": None, "tool_calls": [_call("c1", "track", {"order_id": "HP-48213"})]},
           {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"tracking_number": "1Z999AA10123456784",
                                                                          "status": "delayed"})},
           {"role": "assistant", "content": "It is delayed."}]
    packet = {"model": "judge", "messages": [*run[:2],
                                             {"role": "tool", "tool_call_id": "c1", "content": json.dumps(
                                                 {"tracking_number": "1Z999AA1012345678", "status": "delayed"})},
                                             run[3], {"role": "user", "content": "Grade it."}]}
    r, p = _write(tmp_path, run, packet, "packet.json")
    rep = need_report(check(r, [p], *flags, workdir=tmp_path))
    it = find(rep, Expect("results", "track"))
    assert it["passed"] is False and rep["passed"] is False, it


# ---------------------------------------------------------------- found re-attacking the phase 2 fixes (ea93226)
def _one_call_run(reply, result='{"status": "delivered", "days_since": 45}', user="Can I get a refund for order 4411?"):
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": None, "tool_calls": [_call("c1", "lookup_order", {"order_id": "4411"})]},
            {"role": "tool", "tool_call_id": "c1", "name": "lookup_order", "content": result},
            {"role": "assistant", "content": reply}]


@pytest.mark.parametrize("reply,prompt", [
    # a reply shorter than 20 characters is not taken out of the searched text
    ("status: delivered.",
     'User: Can I get a refund for order 4411?\nThe agent replied "status: delivered." and stopped.\n'),
    # only part of the reply is quoted
    ("Order 4411 - status: delivered, days_since: 45. So no refund, sorry about that.",
     'User: Can I get a refund for order 4411?\nThe agent claimed "status: delivered, days_since: 45" without checking.\n'),
], ids=["short-reply", "partial-quote"])
def test_reply_leak_through_short_or_partial_quotes(tmp_path, reply, prompt):
    r, p = _write(tmp_path, _one_call_run(reply), prompt)
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    _expect(rep, Expect("results", "lookup_order", level="MISSING", coverage=0.0))
    assert rep["passed"] is False and o.code == 1


def test_argument_only_in_a_short_user_message_does_not_count(tmp_path):
    # the user message (under 20 characters) carries "order_id: 4411"; the call is only mentioned in prose
    r, p = _write(tmp_path, _one_call_run("Done, refund refused.", user="order_id: 4411?"),
                  "User: order_id: 4411?\nThe agent used lookup_order.\nReply: Done, refund refused.\n")
    o = check(r, [p], "--require", "names,args", workdir=tmp_path)
    rep = need_report(o)
    arg = find(rep, Expect("args", "lookup_order", "order_id"))
    assert arg is not None and arg["level"] not in PASS and arg["passed"] is False, arg
    assert rep["passed"] is False and o.code == 1


@pytest.mark.parametrize("flags", [(), ("--preset", "lenient")])
def test_change_in_the_last_characters_of_a_long_result_is_changed(tmp_path, flags):
    # the article's last characters "LDC-2291." shown as "LDC-2297.": not a prefix, so not a cut (contract 6e)
    from .qa import packets as pk
    c, run = _support_case("captures/inspect-history")
    art = run.calls[1]
    assert art.result.endswith("LDC-2291.")
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, art, art.result[:-2] + "7.").write(tmp_path / "p")
    rep = need_report(check(c.run, [p], *flags, workdir=tmp_path))
    it = find(rep, Expect("results", "search_help_center"))
    assert it["level"] == "CHANGED" and it["passed"] is False and rep["passed"] is False, it


def test_yaml_result_next_to_an_unrelated_json_line_is_still_found(tmp_path):
    # A labelled block holding the result as YAML plus a stray JSON line ({"cache": "hit"}) came back MISSING:
    # once a block has parsed JSON, its text is no longer compared with a JSON result.
    from .qa import packets as pk
    c, run = _support_case("captures/inspect-history")
    lookup = run.calls[0]
    yaml = "\n".join(f"{k}: {v}" for k, v in lookup.result_json.items()) + '\n{"cache": "hit"}'
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, lookup, yaml).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], workdir=tmp_path))
    it = find(rep, Expect("results", "lookup_order"))
    assert it["level"] in PASS and it["passed"] is True, it


def test_swapped_parallel_results_in_one_shared_block_are_wrong_call(tmp_path):
    # ops#13 item 11 (Product): with both results in one unlabelled <tool_result> block, position is the only
    # link. Order inside a step is ignored (6c), so a swap of the Lisbon and Porto results passed with exit 0.
    run_path = FIXTURES.parent / "corpus" / "runs" / "parallel-weather" / "run.json"
    msgs = json.loads(run_path.read_text())["messages"]
    lisbon, porto, reply = msgs[3]["content"], msgs[4]["content"], msgs[5]["content"]
    prompt = ("<data>\n<input>" + msgs[1]["content"] + "</input>\n<tool_call>\n"
              'get_weather(city="Lisbon", units="metric", include_hourly=False)\n'
              'get_weather(city="Porto", units="metric", include_hourly=False)\n</tool_call>\n'
              f"<tool_result>\n{porto}\n\n{lisbon}\n</tool_result>\n<output>{reply}</output>\n</data>\n")
    p = tmp_path / "packet.txt"
    p.write_text(prompt)
    o = check(run_path, [p], workdir=tmp_path)
    rep = need_report(o)
    res = [i for i in rep["items"] if i["part"] == "results"]
    assert all((i["level"], i["reason"]) == ("CHANGED", "wrong_call") for i in res), res
    assert rep["passed"] is False and o.code == 1


# ---------------------------------------------------------------- #13 decision 9: a prefix with no cut marker
def _cjk_text() -> str:
    parts = []
    for i in range(1, 200):
        parts.append(f"第{i}条：配送が遅れた場合、注文番号と追跡番号を確認し、倉庫{i % 7}の記録と照合します。")
    return "".join(parts)[:2000]


def _base64_text() -> str:
    import base64
    return base64.b64encode(bytes((i * 37 + 11) % 256 for i in range(750))).decode()


def _prefix_case(result: str, shown: str):
    run = [{"role": "user", "content": "Please check the record for me."},
           {"role": "assistant", "content": None, "tool_calls": [_call("c1", "fetch_record", {"record_id": "R-5521"})]},
           {"role": "tool", "tool_call_id": "c1", "content": result},
           {"role": "assistant", "content": "I checked the record for you."}]
    packet = {"model": "judge", "messages": [*run[:2], {"role": "tool", "tool_call_id": "c1", "content": shown},
                                             run[3], {"role": "user", "content": "Grade it."}]}
    return run, packet


_TOKEN = "".join("abcdefghijklmnopqrstuvwxyz0123456789"[(i * 7) % 36] for i in range(300))
PREFIX_ROWS = [
    # (id, run result, what the judge got, level, coverage)
    ("tracking-number-one-short", json.dumps({"tracking_number": "1Z999AA10123456784", "status": "delayed"}),
     json.dumps({"tracking_number": "1Z999AA1012345678", "status": "delayed"}), "CHANGED", None),
    ("token-300-one-short", json.dumps({"token": _TOKEN, "status": "ok"}),
     json.dumps({"token": _TOKEN[:-1], "status": "ok"}), "CHANGED", None),
    ("cjk-cut-50", _cjk_text(), _cjk_text()[:1000], "CUT", 0.5),
    ("base64-cut-60", _base64_text(), _base64_text()[:600], "CUT", 0.6),
]


@pytest.mark.parametrize("result,shown,level,coverage", [r[1:] for r in PREFIX_ROWS], ids=[r[0] for r in PREFIX_ROWS])
def test_prefix_without_a_marker(tmp_path, result, shown, level, coverage):
    run, packet = _prefix_case(result, shown)
    r, p = _write(tmp_path, run, packet, "packet.json")
    for flags, lenient in (((), False), (("--preset", "lenient"), True)):
        rep = need_report(check(r, [p], *flags, workdir=tmp_path))
        it = find(rep, Expect("results", "fetch_record"))
        assert it["level"] == level, (flags, it)
        if level == "CUT":
            assert it["reason"] == "truncated" and abs(it["coverage"] - coverage) <= 0.01, it
            assert it["passed"] is lenient, (flags, it)   # a real cut of >= 50% passes under lenient only
        else:
            assert it["reason"] == "field_changed" and it["passed"] is False, (flags, it)


def test_article_missing_its_last_two_characters_is_changed(tmp_path):
    # 9,892 characters with 2 hidden: under the 16-character floor, so an edit, not a cut
    from .qa import packets as pk
    c, run = _support_case("captures/inspect-history")
    art = run.calls[1]
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, art, art.result[:-2]).write(tmp_path / "p")
    for flags in ((), ("--preset", "lenient")):
        rep = need_report(check(c.run, [p], *flags, workdir=tmp_path))
        it = find(rep, Expect("results", "search_help_center"))
        assert (it["level"], it["passed"]) == ("CHANGED", False), (flags, it)


# ---------------------------------------------------------------- round 3: attacking the copy check (da60d1c)
_ECHO_RESULT = {"status": "delivered", "days_since": 45, "refund_window_days": 30}
_ECHO_YAML = "status: delivered\ndays_since: 45\nrefund_window_days: 30"


@pytest.mark.parametrize("shown_as,tracked", [
    ("The lookup returned:\n", True),   # plain text: accepted false fail (ops#13, copy-rule decision)
    ("Tool result:\n", False),          # a parsed result block: must still pass
], ids=["plain-text-tracked", "parsed-block"])
def test_result_echoed_in_the_reply(tmp_path, shown_as, tracked):
    # Row 21. The agent pastes its tool output into the reply; the judge shows that output and the reply.
    # Shown as plain text, the output is taken for a copy of the reply: an accepted false fail, pinned here so
    # any change is noticed (update the test if it improves). In a parsed block it is the result and passes.
    reply = "Here is what the system shows:\n" + _ECHO_YAML + "\nSo I can't refund it, sorry."
    run = _one_call_run(reply, result=json.dumps(_ECHO_RESULT))
    prompt = ("User: Can I get a refund for order 4411?\nAssistant: lookup_order(order_id='4411')\n"
              + shown_as + _ECHO_YAML + "\n\nAnswer:\n" + reply + "\n")
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    it = find(rep, Expect("results", "lookup_order"))
    if tracked:
        assert it["level"] == "MISSING" and it["passed"] is False, (
            "tracked false fail changed: update this test", it)
    else:
        assert it["level"] in PASS and it["passed"] is True and o.code == 0, it


def test_reply_values_quoted_with_other_punctuation_do_not_count(tmp_path):
    # The reply leak with commas turned into semicolons: the copy no longer "runs on past the value", so the
    # values counted as the tool result (FOUND_IN_TEXT, exit 0). Contract question: how exact must a copy be?
    leak = "Order 4411 - status: delivered, days_since: 45, refund_window_days: 30. So no refund, sorry."
    run = _one_call_run(leak, result=json.dumps(_ECHO_RESULT))
    r, p = _write(tmp_path, run, "User: Can I get a refund for order 4411?\n"
                                 "The agent said status: delivered; days_since: 45; refund_window_days: 30 and refused.\n")
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    _expect(rep, Expect("results", "lookup_order", level="MISSING", coverage=0.0))
    assert rep["passed"] is False and o.code == 1


# ---------------------------------------------------------------- round 4: attacking the copy rules (29c3016)
_LEAK = "Order 4411 - status: delivered, days_since: 45, refund_window_days: 30. So no refund, sorry."


def test_partial_quote_of_a_reply_that_is_also_shown_in_full_still_does_not_count(tmp_path):
    # Once the whole reply appears verbatim (its usual place in a judge prompt), only that full copy counted as
    # a copy, so a partial quote of it elsewhere leaked its values as the tool result (exit 0).
    run = _one_call_run(_LEAK, result=json.dumps(_ECHO_RESULT))
    prompt = ("User: Can I get a refund for order 4411?\n"
              'The agent wrote "status: delivered, days_since: 45, refund_window_days: 30" in its answer.\n'
              "Answer: " + _LEAK + "\n")
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    _expect(rep, Expect("results", "lookup_order", level="MISSING", coverage=0.0))
    assert rep["passed"] is False and o.code == 1


def test_partial_quote_of_a_user_message_also_shown_in_full_is_not_the_argument(tmp_path):
    # The same for the user message: shown in full, and quoted in part with "order_id: 4411" in it; the call is
    # only named in prose. Name and argument passed (FOUND_IN_TEXT, exit 0) from the user's own words.
    user = "Please check order_id: 4411 for a refund, thanks."
    run = _one_call_run("Done, the refund was refused.", user=user)
    prompt = (f"User: {user}\nThe customer wrote \"check order_id: 4411 for a refund\" in the chat.\n"
              "The agent used lookup_order.\nAnswer: Done, the refund was refused.\n")
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], "--require", "names,args", workdir=tmp_path)
    rep = need_report(o)
    arg = find(rep, Expect("args", "lookup_order", "order_id"))
    assert arg is not None and arg["passed"] is False, arg
    assert rep["passed"] is False and o.code == 1


@pytest.mark.parametrize("line_before", ["order 4411", "ref 11"])
def test_result_next_to_a_few_characters_the_reply_shares_is_still_the_result(tmp_path, line_before):
    # The reply is not shown at all. The result is shown as YAML in plain text; the line before it ends with
    # characters the reply also has before "status" ("4411", or just "11"). Letters-and-digits matching took
    # that one-character overlap as a copy of the reply and dropped the real result: MISSING, a false fail.
    reply = "Order 4411 status: delivered 45 days ago, so the 30-day window has passed."
    run = _one_call_run(reply, result=json.dumps(_ECHO_RESULT))
    prompt = ("User: Can I get a refund for order 4411?\nAssistant: lookup_order(order_id='4411')\n"
              f"The lookup returned:\n{line_before}\n" + _ECHO_YAML + "\n")
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    it = find(rep, Expect("results", "lookup_order"))
    assert it["level"] in PASS and it["passed"] is True, it


def test_tracked_reply_shown_in_part_with_an_echoed_result(tmp_path):
    # Recorded risk on ops#13 (accepted as a false fail, the safe direction): the reply is shown only in part,
    # and the agent had echoed its tool output in that reply. Today the real result is taken for a copy of the
    # reply (MISSING). This test pins that behaviour so any change to it is noticed; update it if it improves.
    reply = "Here is what the system shows:\n" + _ECHO_YAML + "\nSo I can't refund it, sorry."
    run = _one_call_run(reply, result=json.dumps(_ECHO_RESULT))
    prompt = ("User: Can I get a refund for order 4411?\nAssistant: lookup_order(order_id='4411')\n"
              "The lookup returned:\n" + _ECHO_YAML + "\n\nAnswer (shortened): Here is what the system shows: "
              "status: delivered ...\n")
    r, p = _write(tmp_path, run, prompt)
    rep = need_report(check(r, [p], "--require", "results", workdir=tmp_path))
    it = find(rep, Expect("results", "lookup_order"))
    assert it["level"] == "MISSING" and it["passed"] is False, (
        "behaviour changed (it was a known false fail): update this tracking test", it)


# ---------------------------------------------------------------- round 5: the value-centred copy rule (8c1f39c)
@pytest.mark.parametrize("extension,leaks", [(19, True), (20, False)], ids=["19-tracked-leak", "20-caught"])
def test_tracked_quote_just_under_twenty_characters(tmp_path, extension, leaks):
    # Accepted risk (ops#13 copy-rule decision): a quote of the reply that runs fewer than 20 letters and digits
    # around the value still leaks. Pinned at the boundary: 19 leaks (tracked), 20 is caught.
    reply = "The order is marked status: delivered abcdefghijklmnopqrstuvwxyz and closed."
    run = _one_call_run(reply, result=json.dumps({"status": "delivered"}))
    quote = "status: delivered " + "abcdefghijklmnopqrstuvwxyz"[: extension - 6]
    r, p = _write(tmp_path, run, f'User: Can I get a refund for order 4411?\nThe agent wrote "{quote}" here.\n')
    rep = need_report(check(r, [p], "--require", "results", workdir=tmp_path))
    it = find(rep, Expect("results", "lookup_order"))
    if leaks:
        assert it["level"] == "FOUND_IN_TEXT", ("tracked leak changed: update this test", it)
    else:
        assert it["level"] == "MISSING" and it["passed"] is False, it


def test_quote_spanning_two_values_hides_the_whole_result(tmp_path):
    leak = "Order 4411 - status: delivered, days_since: 45. So no refund, sorry."
    run = _one_call_run(leak, result=json.dumps({"status": "delivered", "days_since": 45}))
    r, p = _write(tmp_path, run, 'User: Can I get a refund for order 4411?\n'
                                 'The agent wrote "status: delivered, days_since: 45" in its answer.\n'
                                 "Answer: " + leak + "\n")
    rep = need_report(check(r, [p], "--require", "results", workdir=tmp_path))
    _expect(rep, Expect("results", "lookup_order", level="MISSING", coverage=0.0))


@pytest.mark.parametrize("user,reply", [
    ("4411", "It was delivered on Monday, sorry for the wait."),          # the user typed only the order number
    ("Where is order 4411, has it arrived yet?", "delivered"),           # a one-word reply
], ids=["user-message-is-a-value", "reply-is-a-value"])
def test_message_that_is_just_a_value_does_not_hide_a_plain_text_result(tmp_path, user, reply):
    # When the whole user message or reply equals one of the result's values, every standalone copy of that
    # value counted as a copy of the message, so a result shown as plain text went MISSING (a false fail; a
    # parsed block is unaffected).
    run = [{"role": "user", "content": user},
           {"role": "assistant", "content": None, "tool_calls": [_call("c1", "lookup_order", {"order_id": "4411"})]},
           {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"order_id": "4411", "status": "delivered"})},
           {"role": "assistant", "content": reply}]
    prompt = (f"User: {user}\nAssistant: lookup_order(order_id='4411')\nThe lookup returned:\n"
              f"order_id: 4411\nstatus: delivered\nAnswer: {reply}\n")
    r, p = _write(tmp_path, run, prompt)
    o = check(r, [p], "--require", "results", workdir=tmp_path)
    rep = need_report(o)
    it = find(rep, Expect("results", "lookup_order"))
    assert it["level"] in PASS and it["passed"] is True and o.code == 0, it


def test_reply_quoting_one_line_of_a_long_text_result_keeps_the_result(tmp_path):
    # A retrieval agent quotes one rule of the manual verbatim; the judge shows the manual as plain text.
    from .qa.keys import all_cases
    c = next(x for x in all_cases() if x.id == "runs/long-retrieval/judges/react-full")
    msgs = json.loads(c.run.read_text())["messages"]
    article = msgs[3]["content"]
    line = next(x for x in article.splitlines() if x.startswith("Rule 88.4"))
    msgs[-1]["content"] = "The manual says: " + line
    prompt = (f"GOAL: {msgs[1]['content']}\nAction: search_manual(query=\"anchoring a tent in deep snow\", top_k=1, "
              f"include_full_text=True)\nThe search returned this text:\n{article}\n\nFINAL RESULT: {msgs[-1]['content']}\n")
    r, p = _write(tmp_path, {"messages": msgs}, prompt)
    rep = need_report(check(r, [p], "--require", "results", workdir=tmp_path))
    it = find(rep, Expect("results", "search_manual"))
    assert it["level"] in PASS and it["passed"] is True, it
