# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Event-to-event matching and the JSON report (0.2.0)."""
import json
import pathlib

import jsonschema
import pytest

import judgeproof

from .conftest import RUN, packets

SUPPORT = json.loads(RUN.read_text())
LOOKUP = SUPPORT["messages"][3]["content"]
ARTICLE = SUPPORT["messages"][5]["content"]
ITEM_KEYS = {"part", "step", "tool", "key", "label", "level", "reason", "coverage", "detail", "found_in", "passed"}
ITEM_KEYS = ITEM_KEYS | {"required"}
ALLOWED = {"VERIFIED": {None}, "FOUND_IN_TEXT": {None}, "CUT": {"truncated"},
           "CHANGED": {"field_changed", "field_removed", "wrong_call", "out_of_order", "redacted"},
           "MISSING": {"not_found", "arg_missing", "prose_only", "tool_list_only", "reply_only", "template_only"}}
SCHEMA = json.loads((pathlib.Path(judgeproof.__file__).parent / "report.schema.json").read_text())


def report(cli, tmp_path, *packet_paths, run=RUN, extra=()):
    out = tmp_path / "report.json"
    args = ["input", "check", "--run", run, "--json", out, *extra]
    for p in packet_paths:
        args += ["--packet", p]
    code, text, err = cli(*args)
    rep = json.loads(out.read_text())
    jsonschema.validate(rep, SCHEMA)
    for item in rep["items"]:
        assert item["reason"] in ALLOWED[item["level"]], item
    return code, rep, text


def items(rep, part=None, **match):
    return [i for i in rep["items"] if (part is None or i["part"] == part)
            and all(i.get(k) == v for k, v in match.items())]


def inspect_with(tmp_path, change, name="changed.json"):
    body = json.loads(packets("inspect-history")[0].read_text())
    body["messages"][0]["content"] = change(body["messages"][0]["content"])
    path = tmp_path / name
    path.write_text(json.dumps(body))
    return path


def test_report_shape_on_a_clean_capture(cli, tmp_path):
    code, rep, _ = report(cli, tmp_path, packets("inspect-history")[0])
    assert code == 0
    assert rep["schema_version"] == "1" and rep["tool"] == "judgeproof input check" and rep["passed"] is True
    assert rep["settings"]["preset"] == "default" and set(rep["settings"]) >= {"pass_levels", "extractors"}
    assert set(rep["settings"]) == {"preset", "require", "pass_levels", "min_result_coverage", "number_tolerance",
                                    "case_sensitive", "ignore_fields", "redaction_markers", "extractors",
                                    "text_min_value_length", "run_format"}
    from judgeproof import __version__
    assert rep["judgeproof_version"] == __version__
    assert rep["run"] == {"path": str(RUN), "format": "openai_chat", "template": None}
    assert rep["summary"] == {"total": 10, "passed": 10, "failed": 0, "skipped": 0, "not_required": 0,
                              "by_level": {"VERIFIED": 10, "FOUND_IN_TEXT": 0, "CHANGED": 0, "CUT": 0, "MISSING": 0},
                              "template": None}
    assert rep["skipped"] == []
    assert all(set(i) == ITEM_KEYS and i["reason"] is None for i in rep["items"])
    assert [i["part"] for i in rep["items"]] == ["user", "names", "args", "args", "results", "names", "args",
                                                  "args", "results", "reply"]
    (arg,) = items(rep, "args", key="order_id")
    assert arg == {"part": "args", "step": 2, "tool": "lookup_order", "key": "order_id",
                   "label": "argument 'order_id' of 'lookup_order' (step 2)", "required": True,
                   "level": "VERIFIED", "reason": None,
                   "coverage": None,
                   "detail": "matches", "passed": True,
                   "found_in": {"packet": str(packets("inspect-history")[0]), "extractor": "call_syntax",
                                "path": arg["found_in"]["path"]}}
    assert all(i["coverage"] == 1.0 for i in items(rep, "results"))


def test_every_route_reports_verified_or_found(cli, tmp_path):
    # The six routes that pass reach the judge in parsed form: everything VERIFIED.
    for route in ("deepeval-testcase", "deepeval-trace", "inspect-history", "opik-task-completion",
                  "opik-trajectory", "phoenix-tool-response"):
        _, rep, _ = report(cli, tmp_path, *packets(route))
        assert {i["level"] for i in rep["items"]} == {"VERIFIED"}, route


def test_changed_argument_is_named(cli, tmp_path):
    path = inspect_with(tmp_path, lambda s: s.replace("order_id='HP-48213'", "order_id='HP-48218'"))
    code, rep, _ = report(cli, tmp_path, path)
    assert code == 1
    (arg,) = items(rep, "args", key="order_id")
    assert arg["level"] == "CHANGED" and arg["reason"] == "field_changed" and not arg["passed"]
    assert "HP-48213 -> HP-48218" in arg["detail"]
    assert items(rep, "names", tool="lookup_order")[0]["level"] == "VERIFIED"
    assert items(rep, "args", key="account_id")[0]["level"] == "VERIFIED"


def test_changed_and_removed_result_fields(cli, tmp_path):
    def change(s):
        return s.replace('"status": "delayed", ', '"status": "held", ').replace('"carrier": "UPS", ', "")
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, change))
    (res,) = items(rep, "results", tool="lookup_order")
    assert res["level"] == "CHANGED" and res["reason"] == "field_changed" and 0 < res["coverage"] < 1
    assert "'status' delayed -> held" in res["detail"] and "'carrier' missing" in res["detail"]


@pytest.mark.parametrize("share", [0.1, 0.5, 0.9])
def test_cut_result_reports_its_share(cli, tmp_path, share):
    path = inspect_with(tmp_path, lambda s: s.replace(ARTICLE, ARTICLE[: int(len(ARTICLE) * share)]))
    code, rep, _ = report(cli, tmp_path, path)
    (res,) = items(rep, "results", tool="search_help_center")
    assert res["level"] == "CUT" and res["reason"] == "truncated" and abs(res["coverage"] - share) < 0.01
    assert not res["passed"]
    code, rep, _ = report(cli, tmp_path, path, extra=("--preset", "lenient"))
    assert code == (0 if share >= 0.5 else 1)


def test_missing_result_and_result_linked_to_the_wrong_call(cli, tmp_path):
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, lambda s: s.replace(LOOKUP, "")))
    res = items(rep, "results", tool="lookup_order")[0]
    assert res["level"] == "MISSING" and res["reason"] == "not_found" and res["coverage"] == 0.0

    def swap(s):
        return s.replace(LOOKUP, "\0").replace(ARTICLE, LOOKUP).replace("\0", ARTICLE)
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, swap))
    for res in items(rep, "results"):
        assert res["level"] == "CHANGED" and res["reason"] == "wrong_call" and not res["passed"]


def test_steps_out_of_order(cli, tmp_path):
    def reorder(s):
        a = s.index("Assistant (")
        b = s.index("Assistant (", a + 1)
        c = s.index("Assistant (", b + 1)
        return s[:a] + s[b:c] + s[a:b] + s[c:]
    code, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, reorder))
    (order,) = items(rep, "order")
    assert code == 1 and order["level"] == "CHANGED" and not order["passed"]
    _, rep, _ = report(cli, tmp_path, packets("inspect-history")[0])
    assert items(rep, "order") == []


def test_blank_step_item(cli, tmp_path):
    code, rep, _ = report(cli, tmp_path, packets("inspect-default")[0])
    (blank,) = items(rep, "blank_step")
    assert blank["step"] == 2 and blank["level"] == "MISSING" and blank["passed"] is False


def test_strict_preset_fails_what_only_text_search_found(cli, tmp_path):
    def kv(s):
        return s.replace("lookup_order(order_id='HP-48213', account_id='ACCT-90517')",
                         "called lookup_order with order_id=HP-48213 account_id=ACCT-90517")
    path = inspect_with(tmp_path, kv)
    code, rep, _ = report(cli, tmp_path, path)
    assert code == 0
    assert items(rep, "names", tool="lookup_order")[0]["level"] == "FOUND_IN_TEXT"
    code, rep, _ = report(cli, tmp_path, path, extra=("--preset", "strict"))
    assert code == 1 and items(rep, "names", tool="lookup_order")[0]["level"] == "MISSING"


def _settings_file(tmp_path, body):
    path = tmp_path / "settings.toml"
    path.write_text("[input]\n" + body)
    return ("--config", path)


def test_redaction_markers_setting(cli, tmp_path):
    path = inspect_with(tmp_path, lambda s: s.replace("1Z999AA10123456784", "[REDACTED]"))
    code, rep, _ = report(cli, tmp_path, path)
    res = items(rep, "results", tool="lookup_order")[0]
    assert code == 1 and res["level"] == "CHANGED" and res["reason"] == "field_changed"
    code, rep, _ = report(cli, tmp_path, path, extra=_settings_file(tmp_path, "redaction_markers = ['[REDACTED]']\n"))
    res = items(rep, "results", tool="lookup_order")[0]
    # the judge didn't see it, so not VERIFIED; it passes because the marker is allowed
    assert code == 0 and res["level"] == "CHANGED" and res["reason"] == "redacted" and res["passed"]
    code, rep, _ = report(cli, tmp_path, path, extra=("--preset", "strict") + _settings_file(
        tmp_path, "redaction_markers = ['[REDACTED]']\n"))
    assert code == 0   # under strict too: allowed by the marker setting, not claimed as seen
    # a whole result replaced by the marker is not a redaction
    whole = inspect_with(tmp_path, lambda s: s.replace(LOOKUP, "[REDACTED]"), "whole.json")
    code, rep, _ = report(cli, tmp_path, whole, extra=_settings_file(tmp_path, "redaction_markers = ['[REDACTED]']\n"))
    assert code == 1 and not items(rep, "results", tool="lookup_order")[0]["passed"]
    # a partial mask is not a redaction
    path = inspect_with(tmp_path, lambda s: s.replace("1Z999AA10123456784", "1Z999[REDACTED]"), "partial.json")
    code, rep, _ = report(cli, tmp_path, path, extra=_settings_file(tmp_path, "redaction_markers = ['[REDACTED]']\n"))
    assert code == 1 and items(rep, "results", tool="lookup_order")[0]["level"] == "CHANGED"


def test_ignore_fields_setting(cli, tmp_path):
    path = inspect_with(tmp_path, lambda s: s.replace("1Z999AA10123456784", "1Z000").replace(
        "account_id='ACCT-90517'", "account_id='ACCT-1'"))
    assert report(cli, tmp_path, path)[0] == 1
    code, rep, _ = report(cli, tmp_path, path, extra=_settings_file(
        tmp_path, "ignore_fields = ['tracking_number', 'account_id']\n"))
    assert code == 0 and items(rep, "args", key="account_id") == []


def test_number_tolerance_and_case_settings(cli, tmp_path):
    path = inspect_with(tmp_path, lambda s: s.replace("max_results=1)", "max_results=1.2)").replace(
        '"status": "delayed"', '"status": "DELAYED"'))
    _, rep, _ = report(cli, tmp_path, path)
    assert items(rep, "args", key="max_results")[0]["level"] == "CHANGED"
    assert items(rep, "results", tool="lookup_order")[0]["level"] == "CHANGED"
    code, rep, _ = report(cli, tmp_path, path, extra=_settings_file(
        tmp_path, "number_tolerance = 0.5\ncase_sensitive = false\n"))
    assert code == 0


def test_extractors_setting(cli, tmp_path):
    p = packets("inspect-history")[0]
    code, rep, _ = report(cli, tmp_path, p, extra=_settings_file(tmp_path, "extractors = ['native', 'text']\n"))
    assert code == 0 and items(rep, "names")[0]["level"] == "FOUND_IN_TEXT"
    code, rep, _ = report(cli, tmp_path, p, extra=_settings_file(tmp_path, "extractors = ['native', 'json']\n"))
    assert code == 1


def test_text_min_value_length_and_skipped_values(cli, tmp_path):
    run = tmp_path / "run.json"
    run.write_text(json.dumps([
        {"role": "user", "content": "tags?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "tags", "arguments": '{"n": 2, "kind": "all"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '["ab", "cd"]'},
        {"role": "assistant", "content": "done"}]))
    pk = tmp_path / "p.txt"
    pk.write_text("tags?\ncalled tags with kind: all\nthe agent saw ab and cd\ndone\n")
    code, rep, out = report(cli, tmp_path, pk, run=run, extra=("--require", "args,results"))
    # the call is only found by text search, and n=2 is too short to search for: not checked, listed
    assert [i["key"] for i in items(rep, "args")] == ["kind"] and rep["summary"]["skipped"] == 1
    assert rep["skipped"][0]["label"] == "argument 'n' of 'tags' (step 1)" and rep["skipped"][0]["value"] == 2
    assert "not checked: 1 short value" in out
    assert items(rep, "results")[0]["level"] == "MISSING"   # nothing long enough to check on its own
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "args,results") + _settings_file(
        tmp_path, "text_min_value_length = 1\n"))
    assert rep["summary"]["skipped"] == 0 and items(rep, "args", key="n")[0]["level"] == "MISSING"
    assert items(rep, "results")[0]["level"] == "FOUND_IN_TEXT"
    # a short value a parser found is always checked
    pk.write_text("tags?\ntags(n=3, kind='all')\ndone\n")
    _, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "args"))
    assert items(rep, "args", key="n")[0]["level"] == "CHANGED" and rep["summary"]["skipped"] == 0
    pk.write_text("tags?\ntags(kind='all')\ndone\n")
    _, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "args"))
    n = items(rep, "args", key="n")[0]
    assert n["level"] == "MISSING" and n["reason"] == "arg_missing"
    # a call that never reached the judge: its short argument is MISSING, not skipped
    pk.write_text("tags?\ndone\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "args"))
    assert code == 1 and {i["reason"] for i in items(rep, "args")} == {"arg_missing"} and rep["skipped"] == []


# ---- runs beyond the support run ----

def _run(tmp_path, messages):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(messages))
    return path


def test_same_tool_twice_and_parallel_calls(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Compare orders A-100 and B-200."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"id": "A-100"}'}},
            {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"id": "B-200"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "held", "total": 19.5}'},
        {"role": "tool", "tool_call_id": "c2", "content": '{"status": "sent", "total": 7}'},
        {"role": "assistant", "content": "A-100 is held; B-200 was sent."}])
    both = ("Compare orders A-100 and B-200.\nAction: lookup(id='A-100')\nObservation: {\"status\": \"held\", "
            "\"total\": 19.50}\nAction: lookup(id='B-200')\nObservation: {\"status\": \"sent\", \"total\": 7.0}\n"
            "Final Answer: A-100 is held; B-200 was sent.\n")
    pk = tmp_path / "both.txt"
    pk.write_text(both)
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 0, rep
    one = tmp_path / "one.txt"
    one.write_text(both.replace("Action: lookup(id='B-200')\nObservation: {\"status\": \"sent\", \"total\": 7.0}\n",
                                ""))
    code, rep, _ = report(cli, tmp_path, one, run=run)
    names = items(rep, "names")
    assert code == 1 and [n["level"] for n in names] == ["VERIFIED", "MISSING"]
    assert items(rep, "args", key="id")[1]["level"] == "MISSING"


def test_nested_arguments_floats_booleans_and_unicode(cli, tmp_path):
    args = {"filters": {"status": "open", "max_total": 20.5}, "notify": True, "note": "café ☕"}
    run = _run(tmp_path, [
        {"role": "user", "content": "Find open orders."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "find", "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": "c1", "content": ""},
        {"role": "assistant", "content": "None found."}])
    pk = tmp_path / "p.txt"
    pk.write_text("Find open orders.\nTool call: " + json.dumps({"name": "find", "arguments": args}) +
                  "\nTool result: (empty)\nNone found.\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 0, rep
    assert {i["key"]: i["level"] for i in items(rep, "args")} == {"filters": "VERIFIED", "notify": "VERIFIED",
                                                                  "note": "VERIFIED"}
    changed = dict(args, filters={"status": "closed", "max_total": 20.5})
    pk.write_text(pk.read_text().replace(json.dumps(args), json.dumps(changed)))
    _, rep, _ = report(cli, tmp_path, pk, run=run)
    (f,) = items(rep, "args", key="filters")
    assert f["level"] == "CHANGED" and "'filters.status' open -> closed" in f["detail"]


def test_native_structured_judge_request(cli, tmp_path):
    body = {"model": "judge", "messages": [m for m in SUPPORT["messages"] if m["role"] != "system"]}
    pk = tmp_path / "native.json"
    pk.write_text(json.dumps(body))
    code, rep, _ = report(cli, tmp_path, pk)
    assert code == 0
    assert {i["found_in"]["extractor"] for i in rep["items"]} == {"native"}


def test_reason_codes_for_missing_items(cli, tmp_path):
    def prose(s):
        return s.replace("lookup_order(order_id='HP-48213', account_id='ACCT-90517')",
                         "The agent should use the tool lookup_order first.")
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, prose))
    assert items(rep, "names", tool="lookup_order")[0]["reason"] == "prose_only"
    assert items(rep, "blank_step")[0]["reason"] == "not_found"
    # Phoenix with the calls removed: the tools are only in its list of available tools
    body = json.loads(packets("phoenix-tool-selection")[0].read_text())
    text = body["messages"][0]["content"]
    start, end = text.index("<output>"), text.index("</output>")
    body["messages"][0]["content"] = text[:start] + "<output>\n" + text[end:]
    pk = tmp_path / "toollist.json"
    pk.write_text(json.dumps(body))
    _, rep, _ = report(cli, tmp_path, pk, extra=("--require", "names"))
    assert {i["reason"] for i in items(rep, "names")} == {"tool_list_only"}


def test_reply_only_reason(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Can I get a refund for order 4411?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "4411"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "delivered", "days_since": 45}'},
        {"role": "assistant", "content": "Your order was delivered 45 days ago, so no refund."}])
    pk = tmp_path / "p.txt"
    pk.write_text("Can I get a refund for order 4411?\nlookup_order(order_id='4411')\n"
                  "Reply: Your order was delivered 45 days ago, so no refund.\n")
    _, rep, _ = report(cli, tmp_path, pk, run=run)
    res = items(rep, "results")[0]
    assert res["level"] == "MISSING" and res["reason"] == "reply_only"


def test_reasons_are_from_the_fixed_list(cli, tmp_path):
    for route in ("inspect-default", "promptfoo-goal-success", "promptfoo-llm-rubric"):
        _, rep, _ = report(cli, tmp_path, *packets(route))
        assert all(i["coverage"] is not None for i in items(rep, "results"))


def test_order_inside_one_step_is_ignored(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Compare orders A-100 and B-200."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"id": "A-100"}'}},
            {"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": '{"id": "B-200"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "held"}'},
        {"role": "tool", "tool_call_id": "c2", "content": '{"status": "sent"}'},
        {"role": "assistant", "content": "Done: A-100 held, B-200 sent."}])
    pk = tmp_path / "p.txt"
    pk.write_text("Compare orders A-100 and B-200.\n<tool_call>\nlookup(id='B-200')\nlookup(id='A-100')\n</tool_call>\n"
                  "Done: A-100 held, B-200 sent.\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "names,args"))
    assert code == 0 and items(rep, "order") == []


def test_tool_names_match_exactly_whatever_case_sensitive_says(cli, tmp_path):
    path = inspect_with(tmp_path, lambda s: s.replace("lookup_order(order_id", "Lookup_Order(order_id"))
    _, rep, _ = report(cli, tmp_path, path, extra=_settings_file(tmp_path, "case_sensitive = false\n"))
    assert items(rep, "names", tool="lookup_order")[0]["level"] != "VERIFIED"


def test_unknown_request_envelope_is_parsed(cli, tmp_path):
    prompt = json.loads(packets("inspect-history")[0].read_text())["messages"][0]["content"]
    for body in ({"model": "gemini", "contents": [{"role": "user", "parts": [{"text": prompt}]}]},
                 {"model": "o5", "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}]}):
        pk = tmp_path / "envelope.json"
        pk.write_text(json.dumps(body))
        code, rep, _ = report(cli, tmp_path, pk)
        assert code == 0 and {i["level"] for i in rep["items"]} == {"VERIFIED"}, body.keys()
    # a custom field: parsed, but the model may not read it, so capped at FOUND_IN_TEXT
    pk.write_text(json.dumps({"job": {"payload": {"judge_prompt": prompt}}}))
    code, rep, _ = report(cli, tmp_path, pk)
    assert code == 0 and {i["level"] for i in rep["items"]} == {"FOUND_IN_TEXT"}
    assert "not a known prompt field" in items(rep, "names")[0]["detail"]
    code, rep, _ = report(cli, tmp_path, pk, extra=("--preset", "strict"))
    assert code == 1


def test_cut_json_result_is_cut(cli, tmp_path):
    # the lookup is 208 characters: shown half with a marker it is CUT; with no marker it is too short
    # for a bare prefix to count as a cut (decision 9), so it is CHANGED
    cut = LOOKUP[: len(LOOKUP) // 2]
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, lambda s: s.replace(LOOKUP, cut + " [truncated]")))
    res = items(rep, "results", tool="lookup_order")[0]
    assert res["level"] == "CUT" and res["reason"] == "truncated" and 0.3 < res["coverage"] < 0.7
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, lambda s: s.replace(LOOKUP, cut)))
    res = items(rep, "results", tool="lookup_order")[0]
    assert res["level"] == "CHANGED" and res["reason"] == "field_changed"


def test_decision_9_prefix_rule(cli, tmp_path):
    # the article (9,892 characters) cut without a marker is CUT; losing only its last 10 characters is CHANGED
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, lambda s: s.replace(ARTICLE, ARTICLE[:-10])))
    assert items(rep, "results", tool="search_help_center")[0]["level"] == "CHANGED"
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, lambda s: s.replace(ARTICLE, ARTICLE[:-40])))
    assert items(rep, "results", tool="search_help_center")[0]["level"] == "CUT"


def test_unrequired_parts_are_reported_not_required(cli, tmp_path):
    code, rep, out = report(cli, tmp_path, packets("inspect-default")[0], extra=("--require", "user,reply"))
    hidden = items(rep, required=False)
    assert code == 0 and rep["summary"]["not_required"] == len(hidden) > 0
    assert all(i["passed"] for i in hidden) and {i["part"] for i in hidden} == {"names", "args", "results"}
    assert items(rep, "blank_step") == [] and "not required: names, args, results" in out
    assert "tool name" not in out


def test_string_field_cut_inside_valid_json_is_cut(cli, tmp_path):
    body = json.loads(packets("deepeval-trace")[0].read_text())
    escaped = json.dumps(ARTICLE)[1:-1]
    block = body["messages"][0]["content"][0]
    assert escaped in block["text"]
    block["text"] = block["text"].replace(escaped, json.dumps(ARTICLE[:3000] + " [truncated]")[1:-1])
    pk = tmp_path / "cut.json"
    pk.write_text(json.dumps(body))
    _, rep, _ = report(cli, tmp_path, pk)
    res = items(rep, "results", tool="search_help_center")[0]
    assert res["level"] == "CUT" and res["reason"] == "truncated"
    assert abs(res["coverage"] - 3000 / len(ARTICLE)) < 0.01, res


def test_parallel_calls_order_ignored_but_links_kept(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Weather in Lisbon and Porto?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lisbon"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Porto"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 21, "sky": "sunny"}'},
        {"role": "tool", "tool_call_id": "c2", "content": '{"temp_c": 17, "sky": "cloudy"}'},
        {"role": "assistant", "content": "Lisbon 21C sunny, Porto 17C cloudy."}])
    porto = 'Observation: {"temp_c": 17, "sky": "cloudy"}'
    lisbon = 'Observation: {"temp_c": 21, "sky": "sunny"}'
    ok = (f"Weather in Lisbon and Porto?\nAction: get_weather(city='Porto')\n{porto}\n"
          f"Action: get_weather(city='Lisbon')\n{lisbon}\nFinal Answer: Lisbon 21C sunny, Porto 17C cloudy.\n")
    pk = tmp_path / "p.txt"
    pk.write_text(ok)
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 0 and items(rep, "order") == []   # order inside one step is ignored
    pk.write_text(ok.replace(porto, "\0").replace(lisbon, porto).replace("\0", lisbon))
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 1 and {i["reason"] for i in items(rep, "results")} == {"wrong_call"}


def test_order_item_reason(cli, tmp_path):
    def reorder(s):
        a = s.index("Assistant (")
        b = s.index("Assistant (", a + 1)
        c = s.index("Assistant (", b + 1)
        return s[:a] + s[b:c] + s[a:b] + s[c:]
    _, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, reorder))
    assert items(rep, "order")[0]["reason"] == "out_of_order"


def test_ids_with_leading_zeros_never_match_numbers(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Ship to ZIP 02139."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "quote", "arguments": '{"zip": "02139"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"price": 12.5}'},
        {"role": "assistant", "content": "Shipping is $12.50."}])
    pk = tmp_path / "p.txt"
    pk.write_text("Ship to ZIP 02139.\nquote(zip=2139)\nObservation: {\"price\": 12.50}\nShipping is $12.50.\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 1 and items(rep, "args", key="zip")[0]["level"] == "CHANGED"
    assert items(rep, "results")[0]["level"] == "VERIFIED"


# ---- QA phase 2 findings (woqsi/ops#5) ----

def test_reply_quoted_mid_sentence_is_not_the_result(cli, tmp_path):
    reply = "Order 4411 - status: delivered, days_since: 45. So no refund, sorry."
    run = _run(tmp_path, [
        {"role": "user", "content": "Can I get a refund for order 4411?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "4411"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "delivered", "days_since": 45}'},
        {"role": "assistant", "content": reply}])
    pk = tmp_path / "p.txt"
    pk.write_text(f'User: Can I get a refund for order 4411?\nThe agent wrote "{reply}" and the customer complained.\n')
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "results"))
    res = items(rep, "results")[0]
    assert code == 1 and res["level"] == "MISSING" and res["reason"] == "reply_only"


def test_changed_last_line_is_changed_not_cut(cli, tmp_path):
    path = inspect_with(tmp_path, lambda s: s.replace("one-time $10 store credit", "one-time $50 store credit"))
    code, rep, _ = report(cli, tmp_path, path, extra=("--preset", "lenient"))
    res = items(rep, "results", tool="search_help_center")[0]
    assert code == 1 and res["level"] == "CHANGED"


def test_one_result_block_per_parallel_call_is_linked_in_order(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Weather in Lisbon and Porto?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lisbon"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Porto"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 21, "sky": "sunny"}'},
        {"role": "tool", "tool_call_id": "c2", "content": '{"temp_c": 17, "sky": "cloudy"}'},
        {"role": "assistant", "content": "Lisbon 21C sunny, Porto 17C cloudy."}])
    lis, por = '{"temp_c": 21, "sky": "sunny"}', '{"temp_c": 17, "sky": "cloudy"}'
    text = ("Weather in Lisbon and Porto?\n<tool_call>get_weather(city='Lisbon')</tool_call>\n"
            "<tool_call>get_weather(city='Porto')</tool_call>\n<tool_result>{a}</tool_result>\n"
            "<tool_result>{b}</tool_result>\n<output>Lisbon 21C sunny, Porto 17C cloudy.</output>\n")
    pk = tmp_path / "p.txt"
    pk.write_text(text.format(a=lis, b=por))
    assert report(cli, tmp_path, pk, run=run)[0] == 0
    pk.write_text(text.format(a=por, b=lis))
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 1 and {i["reason"] for i in items(rep, "results")} == {"wrong_call"}


def test_changed_rare_argument_keeps_the_call_matched(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Check credits for C-118 twice."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_credits",
                                                          "arguments": '{"customer_id": "C-118", "expired": false}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Error 503"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "get_credits",
                                                          "arguments": '{"customer_id": "C-118", "expired": false}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "[]"},
        {"role": "assistant", "content": "No open credits."}])
    pk = tmp_path / "p.txt"
    pk.write_text("Check credits for C-118 twice.\nAction: get_credits(customer_id='C-113', expired=False)\n"
                  "Observation: Error 503\nAction: get_credits(customer_id='C-118', expired=False)\n"
                  "Observation: []\nFinal Answer: No open credits.\n")
    _, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "names,args"))
    assert [i["level"] for i in items(rep, "names")] == ["VERIFIED", "VERIFIED"]
    assert [i["level"] for i in items(rep, "args", key="customer_id")] == ["CHANGED", "VERIFIED"]


def test_responses_items_run_without_calls_read_exits_2(cli, tmp_path):
    run = _run(tmp_path, [{"role": "user", "content": "hi"},
                          {"type": "function_call", "name": "f", "arguments": "{}", "call_id": "x"},
                          {"type": "function_call_output", "call_id": "x", "output": "ok"}])
    code, _, err = cli("input", "check", "--run", run, "--packet", packets("inspect-history")[0])
    # woqsi/ops#97: the message names the items the reader can't read
    assert code == 2 and "can't be read as openai_chat" in err and "type 'function_call' (OpenAI Responses)" in err


# ---- QA rows 13-18 and decisions 9-11 (woqsi/ops#5, #13) ----

def _leak_run(tmp_path, reply, user="Can I get a refund for order 4411?"):
    return _run(tmp_path, [
        {"role": "user", "content": user},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "4411"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "delivered", "days_since": 45}'},
        {"role": "assistant", "content": reply}])


@pytest.mark.parametrize("reply,quote", [
    ("status: delivered.", 'The agent said "status: delivered." to the customer.'),
    ("Order 4411 - status: delivered, days_since: 45. So no refund.", 'It quoted "status: delivered, days_since: 45" back.'),
])
def test_short_or_partial_quote_of_the_reply_is_not_the_result(cli, tmp_path, reply, quote):
    pk = tmp_path / "p.txt"
    pk.write_text(f"User: Can I get a refund for order 4411?\n{quote}\n")
    code, rep, _ = report(cli, tmp_path, pk, run=_leak_run(tmp_path, reply), extra=("--require", "results"))
    assert code == 1 and items(rep, "results")[0]["level"] == "MISSING"


def test_value_in_a_short_user_message_is_not_the_argument(cli, tmp_path):
    pk = tmp_path / "p.txt"
    pk.write_text("User: order_id: 4411?\nThe agent used lookup_order.\nReply: Done, refund refused.\n")
    code, rep, _ = report(cli, tmp_path, pk, run=_leak_run(tmp_path, "Done, refund refused.", user="order_id: 4411?"),
                          extra=("--require", "names,args"))
    assert code == 1 and items(rep, "args")[0]["level"] == "MISSING"


def test_yaml_result_still_counts_when_the_reply_repeats_a_line(cli, tmp_path):
    pk = tmp_path / "p.txt"
    pk.write_text("User: Can I get a refund for order 4411?\nTool result:\nstatus: delivered\ndays_since: 45\n"
                  "Reply: Your order status: delivered. No refund, sorry.\n")
    code, rep, _ = report(cli, tmp_path, pk, run=_leak_run(tmp_path, "Your order status: delivered. No refund, sorry."),
                          extra=("--require", "results"))
    assert code == 0 and items(rep, "results")[0]["level"] == "FOUND_IN_TEXT"


def test_yaml_result_next_to_a_stray_json_line(cli, tmp_path):
    yaml = "\n".join(f"{k}: {v}" for k, v in json.loads(LOOKUP).items()) + '\n{"cache": "hit"}'
    code, rep, _ = report(cli, tmp_path, inspect_with(tmp_path, lambda s: s.replace(LOOKUP, yaml)))
    assert code == 0 and items(rep, "results", tool="lookup_order")[0]["level"] == "FOUND_IN_TEXT"


def test_swapped_json_results_in_one_shared_block_are_wrong_call(cli, tmp_path):
    run = _run(tmp_path, [
        {"role": "user", "content": "Weather in Lisbon and Porto?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lisbon"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Porto"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 21, "sky": "sunny"}'},
        {"role": "tool", "tool_call_id": "c2", "content": '{"temp_c": 17, "sky": "cloudy"}'},
        {"role": "assistant", "content": "Lisbon 21C sunny, Porto 17C cloudy."}])
    lis, por = '{"temp_c": 21, "sky": "sunny"}', '{"temp_c": 17, "sky": "cloudy"}'
    text = ("<input>Weather in Lisbon and Porto?</input>\n<tool_call>\nget_weather(city='Lisbon')\n"
            "get_weather(city='Porto')\n</tool_call>\n<tool_result>\n{a}\n\n{b}\n</tool_result>\n"
            "<output>Lisbon 21C sunny, Porto 17C cloudy.</output>\n")
    pk = tmp_path / "p.txt"
    pk.write_text(text.format(a=lis, b=por))
    assert report(cli, tmp_path, pk, run=run)[0] == 0
    pk.write_text(text.format(a=por, b=lis))
    code, rep, _ = report(cli, tmp_path, pk, run=run)
    assert code == 1 and {i["reason"] for i in items(rep, "results")} == {"wrong_call"}


def test_user_and_reply_need_a_listed_label_and_20_characters(cli, tmp_path):
    run = _leak_run(tmp_path, "No refund, the window has passed.")
    pk = tmp_path / "p.txt"
    pk.write_text("[BEGIN TASK (ab12)]\nCan I get a refund for order 4411?\n[END TASK (ab12)]\n"
                  "Reply: No refund, the window has passed.\n")
    _, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "user,reply"))
    user, reply = items(rep, "user")[0], items(rep, "reply")[0]
    assert user["level"] == "VERIFIED" and "[BEGIN TASK (ab12)]" in user["found_in"]["path"]
    assert reply["level"] == "FOUND_IN_TEXT"    # "Reply:" is not on the list
    short = _leak_run(tmp_path, "No.", user="Refund 4411?")
    pk.write_text("User: Refund 4411?\nAnswer: No.\n")
    _, rep, _ = report(cli, tmp_path, pk, run=short, extra=("--require", "user,reply"))
    assert {i["level"] for i in rep["items"] if i["required"]} == {"FOUND_IN_TEXT"}   # under 20 characters


def test_result_pasted_into_the_reply(cli, tmp_path):
    # QA rows 21/25: the agent pastes its tool output into the reply and the judge shows both.
    yaml = "status: delivered\ndays_since: 45"
    reply = "Here is what the system shows:\n" + yaml + "\nSo I can't refund it, sorry."
    run = _leak_run(tmp_path, reply)
    pk = tmp_path / "p.txt"
    # in a parsed result block it is the result
    pk.write_text("User: Can I get a refund for order 4411?\nlookup_order(order_id='4411')\nObservation: " + yaml +
                  "\n\nAnswer:\n" + reply + "\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "results"))
    assert code == 0 and items(rep, "results")[0]["passed"]
    # as plain text it can't be told from a copy of the reply: a known false fail (the safe direction)
    pk.write_text("User: Can I get a refund for order 4411?\nThe lookup returned:\n" + yaml + "\n\nAnswer:\n" + reply + "\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "results"))
    assert code == 1 and items(rep, "results")[0]["level"] == "MISSING"


def test_a_few_characters_shared_with_the_reply_do_not_make_a_copy(cli, tmp_path):
    reply = "Order 4411 status: delivered 45 days ago, so no refund."
    pk = tmp_path / "p.txt"
    pk.write_text("User: Can I get a refund for order 4411?\nThe lookup returned:\norder 4411\n"
                  "status: delivered\ndays_since: 45\n")
    code, rep, _ = report(cli, tmp_path, pk, run=_leak_run(tmp_path, reply), extra=("--require", "results"))
    assert code == 0 and items(rep, "results")[0]["level"] == "FOUND_IN_TEXT"


def test_reply_copy_with_other_punctuation_is_still_a_copy(cli, tmp_path):
    # QA row 22 (provisional): commas turned into semicolons
    reply = "Order 4411 - status: delivered, days_since: 45. So no refund, sorry."
    pk = tmp_path / "p.txt"
    pk.write_text("User: Can I get a refund for order 4411?\nThe agent said status: delivered; days_since: 45 and left.\n")
    code, rep, _ = report(cli, tmp_path, pk, run=_leak_run(tmp_path, reply), extra=("--require", "results"))
    assert code == 1 and items(rep, "results")[0]["level"] == "MISSING"


def test_short_whole_message_does_not_hide_values(cli, tmp_path):
    # QA row 26: the user typed only "4411"; the result's order_id 4411 shown as plain text still counts
    run = _run(tmp_path, [
        {"role": "user", "content": "4411"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"order_id": "4411"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"order_id": "4411", "status": "delivered"}'},
        {"role": "assistant", "content": "Delivered."}])
    pk = tmp_path / "p.txt"
    pk.write_text("User: 4411\nThe lookup returned:\norder_id: 4411\nstatus: delivered\n")
    code, rep, _ = report(cli, tmp_path, pk, run=run, extra=("--require", "results"))
    assert code == 0 and items(rep, "results")[0]["level"] == "FOUND_IN_TEXT"


def test_text_search_off_means_yaml_in_a_block_is_not_found(cli, tmp_path):
    yaml = "\n".join(f"{k}: {v}" for k, v in json.loads(LOOKUP).items())
    path = inspect_with(tmp_path, lambda s: s.replace(LOOKUP, yaml))
    code, rep, _ = report(cli, tmp_path, path, extra=_settings_file(
        tmp_path, "extractors = ['native', 'json', 'call_syntax', 'labelled']\n"))
    res = items(rep, "results", tool="lookup_order")[0]
    assert code == 1 and res["level"] == "MISSING"
    assert all((i["found_in"] or {}).get("extractor") != "text" for i in rep["items"])
