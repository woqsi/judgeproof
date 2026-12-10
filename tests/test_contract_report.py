# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The JSON report (`--json OUT`) matches the sprint contract (v3): shape,
the published schema, version/run/summary/skipped, one item per event, levels,
reasons per level, required flags, found_in, steps, and how `passed` follows
from the levels and the settings in effect. Asserts on `level` and `reason`,
never on `detail` text."""
import json

import pytest

from .qa import packets as pk
from .qa.cli import check, need_report
from .qa.keys import ARG_CHANGED, EXTRACTORS, LEVEL_REASONS, LEVELS, PARTS, all_cases, summary_problems
from .qa.runs import read_run

CASES = {c.id: c for c in all_cases()}
SHAPE_CASES = ["captures/inspect-history", "runs/support/judges/responses-items",
               "captures/inspect-default", "captures/opik-task-completion",
               "captures/deepeval-trace", "captures/promptfoo-goal-success", "runs/long-retrieval/judges/react-truncated",
               "runs/nested-ticket/judges/json-in-text", "runs/anthropic-multilingual/judges/native-anthropic",
               "runs/parallel-weather/judges/native-openai"]
ITEM_KEYS = {"part", "step", "tool", "key", "label", "level", "reason", "coverage", "detail", "found_in", "passed",
             "required"}
SETTING_KEYS = {"preset", "require", "pass_levels", "min_result_coverage", "number_tolerance", "case_sensitive",
                "ignore_fields", "redaction_markers", "extractors", "text_min_value_length", "run_format"}
DEFAULTS = {"preset": "default", "require": ["user", "names", "args", "results", "reply"],
            "pass_levels": ["VERIFIED", "FOUND_IN_TEXT"], "min_result_coverage": 1.0, "number_tolerance": 0.0,
            "case_sensitive": True, "ignore_fields": [], "redaction_markers": [],
            "extractors": ["native", "json", "call_syntax", "labelled", "text"], "text_min_value_length": 3,
            "run_format": "auto"}


def _run(case_id, tmp_path, *flags):
    c = CASES[case_id]
    o = check(c.run, c.packets, *flags, workdir=tmp_path)
    return c, o, need_report(o)


@pytest.mark.parametrize("case_id", SHAPE_CASES)
def test_report_shape(case_id, tmp_path):
    c, o, rep = _run(case_id, tmp_path)
    import judgeproof

    assert rep.get("schema_version") == "1"
    assert rep.get("tool") == "judgeproof input check"
    assert rep.get("judgeproof_version") == judgeproof.__version__
    fmt = {"openai": "openai_chat", "anthropic": "anthropic_messages"}[read_run(c.run).format]
    assert isinstance(rep.get("run"), dict) and rep["run"].get("format") == fmt, rep.get("run")
    assert str(rep["run"].get("path", "")).endswith(c.run.name), rep["run"]
    assert isinstance(rep.get("passed"), bool)
    assert not summary_problems(rep, c.skipped), summary_problems(rep, c.skipped)
    assert isinstance(rep.get("settings"), dict) and isinstance(rep.get("items"), list) and rep["items"]
    packets = {str(p.resolve()) for p in c.packets} | {p.name for p in c.packets} | {str(p) for p in c.packets}
    for it in rep["items"]:
        assert ITEM_KEYS <= set(it), f"item lacks {ITEM_KEYS - set(it)}: {it}"
        assert it["part"] in PARTS, it
        assert it["level"] in LEVELS, it
        assert isinstance(it["passed"], bool), it
        assert isinstance(it["label"], str) and it["label"].strip(), it
        assert it["detail"] is None or isinstance(it["detail"], str), it
        assert it["reason"] in LEVEL_REASONS[it["level"]], f"reason not allowed for {it['level']}: {it}"
        assert isinstance(it["required"], bool), it
        if it["part"] != "order":
            assert isinstance(it["step"], int) and not isinstance(it["step"], bool) and it["step"] >= 0, it
        if it["part"] in ("names", "args", "results"):
            assert isinstance(it["tool"], str) and it["tool"], it
        if it["part"] == "args":
            assert isinstance(it["key"], str) and it["key"], it
        elif it["part"] != "results":
            assert it["key"] is None, it
        if it["part"] == "results":
            assert isinstance(it["coverage"], (int, float)) and 0.0 <= it["coverage"] <= 1.0, it
        fi = it["found_in"]
        if it["level"] == "MISSING":
            assert fi is None, f"a MISSING item was found somewhere? {it}"
        if it["level"] in ("VERIFIED", "FOUND_IN_TEXT", "CUT"):
            assert isinstance(fi, dict) and {"packet", "extractor", "path"} <= set(fi), it
            assert fi["extractor"] in EXTRACTORS, it
            assert str(fi["packet"]) in packets or any(str(fi["packet"]).endswith(p.name) for p in c.packets), it
        if it["level"] == "VERIFIED":
            assert fi["extractor"] != "text", f"VERIFIED must come from a parser, not text search: {it}"
        if it["part"] in ("blank_step", "order"):
            assert it["passed"] is False, it
        if it["part"] == "blank_step":
            assert (it["level"], it["reason"]) == ("MISSING", "not_found"), it
        if it["part"] == "order":
            assert (it["level"], it["reason"]) == ("CHANGED", "out_of_order"), it


@pytest.mark.parametrize("case_id", SHAPE_CASES)
def test_one_item_per_event(case_id, tmp_path):
    c, o, rep = _run(case_id, tmp_path)
    run = read_run(c.run)
    items = rep["items"]

    def count(part, tool=None, key=None):
        return sum(1 for i in items if i.get("part") == part and (tool is None or i.get("tool") == tool)
                   and (key is None or i.get("key") == key))
    skipped = {(e.tool, e.key, e.step) for e in c.expected if e.level == "SKIPPED"}
    maybe = {(e.tool, e.key, e.step) for e in c.expected if "SKIPPED" in e.accept}
    assert count("user") == 1 and count("reply") == 1
    for name in {c_.name for c_ in run.calls}:
        calls = [c_ for c_ in run.calls if c_.name == name]
        assert count("names", name) == len(calls), f"names items for {name}"
        assert count("results", name) == len(calls), f"results items for {name}"
        for k in {k for c_ in calls for k in c_.args}:
            want = sum(1 for c_ in calls if k in c_.args and (name, k, c_.step) not in skipped)
            may = sum(1 for c_ in calls if k in c_.args and (name, k, c_.step) in maybe)
            assert want - may <= count("args", name, k) <= want, f"args items for {name}.{k}"
    assert count("names") == len(run.calls)
    for i in items:  # step = 0-based message index (v2 6a)
        if i["part"] == "names":
            assert i["step"] in {c_.step for c_ in run.calls if c_.name == i["tool"]}, i
        if i["part"] == "results":
            assert i["step"] in {c_.result_step for c_ in run.calls if c_.name == i["tool"]}, i


@pytest.mark.parametrize("case_id", SHAPE_CASES)
def test_passed_follows_levels_and_settings(case_id, tmp_path):
    c, o, rep = _run(case_id, tmp_path)
    s = rep["settings"]
    for it in rep["items"]:
        if it["part"] in ("blank_step", "order"):
            continue
        if it["part"] not in s["require"]:  # 6d
            assert it["required"] is False and it["passed"] is True, it
            continue
        assert it["required"] is True, it
        want = it["level"] in s["pass_levels"]
        if it["level"] == "CUT":  # v3 decision 1: the effective pass_levels shows CUT when coverage < 1.0
            if s["min_result_coverage"] < 1.0:
                assert "CUT" in s["pass_levels"], f"coverage < 1.0 must add CUT to the reported pass_levels: {s}"
            want = "CUT" in s["pass_levels"] and it["coverage"] >= s["min_result_coverage"]
        assert it["passed"] is want, f"passed should be {want} for {it} under {s}"
    assert rep["passed"] is all(i["passed"] for i in rep["items"])
    assert o.code == (0 if rep["passed"] else 1)


def test_settings_in_effect_are_reported_with_defaults(tmp_path):
    _, _, rep = _run("captures/inspect-history", tmp_path)
    s = rep["settings"]
    assert SETTING_KEYS <= set(s), f"settings lack {SETTING_KEYS - set(s)}"
    for k, v in DEFAULTS.items():
        got = s[k]
        if isinstance(v, list):
            assert sorted(got) == sorted(v), (k, got)
        else:
            assert got == v, (k, got)


def _mutated(tmp_path, case_id, fn):
    c = CASES[case_id]
    run = read_run(c.run)
    p = fn(pk.Packet.load(c.packets[0]), run).write(tmp_path / "p")
    return run, need_report(check(c.run, [p], workdir=tmp_path))


@pytest.mark.parametrize("new", ["HP-48218", "HP-4821"])
def test_changed_argument(tmp_path, new):
    # PRODUCT 2.2 #4: HP-48213 -> HP-4821 is CHANGED on order_id, and fails under default
    _, rep = _mutated(tmp_path, "captures/inspect-history",
                      lambda p, run: pk.set_args(p, run, run.calls[0], {**run.calls[0].args, "order_id": new}))
    it = next(i for i in rep["items"] if i["part"] == "args" and i["key"] == "order_id")
    assert it["level"] == "CHANGED" and it["reason"] in ARG_CHANGED and it["passed"] is False, it
    assert rep["passed"] is False


def test_changed_and_removed_result_fields(tmp_path):
    def change(p, run):
        new = {**run.calls[0].result_json, "new_eta": "2026-11-28"}
        return pk.set_result(p, run, run.calls[0], json.dumps(new), new)

    def drop(p, run):
        new = {k: v for k, v in run.calls[0].result_json.items() if k != "new_eta"}
        return pk.set_result(p, run, run.calls[0], json.dumps(new), new)
    for fn, reason in ((change, "field_changed"), (drop, "field_removed")):
        _, rep = _mutated(tmp_path, "captures/opik-trajectory", fn)
        it = next(i for i in rep["items"] if i["part"] == "results" and i["tool"] == "lookup_order")
        assert (it["level"], it["reason"]) == ("CHANGED", reason), it


def test_result_linked_to_the_wrong_call(tmp_path):
    _, rep = _mutated(tmp_path, "captures/inspect-history", lambda p, run: pk.swap_results(p, run, *run.calls))
    res = [i for i in rep["items"] if i["part"] == "results"]
    assert len(res) == 2 and all((i["level"], i["reason"]) == ("CHANGED", "wrong_call") for i in res), res


def test_steps_out_of_order_give_one_order_item(tmp_path):
    c = CASES["captures/opik-trajectory"]
    run = read_run(c.run)
    p = pk.reorder(pk.Packet.load(c.packets[0]), run, *run.calls).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], workdir=tmp_path))
    order = [i for i in rep["items"] if i["part"] == "order"]
    assert len(order) == 1 and order[0]["level"] == "CHANGED" and order[0]["passed"] is False, order
    assert rep["passed"] is False


def test_order_item_absent_when_order_is_fine(tmp_path):
    _, _, rep = _run("captures/opik-trajectory", tmp_path)
    assert not [i for i in rep["items"] if i["part"] == "order"]


def test_cut_result_reports_its_share(tmp_path):
    _, _, rep = _run("runs/long-retrieval/judges/react-truncated", tmp_path)
    it = next(i for i in rep["items"] if i["part"] == "results")
    assert it["level"] == "CUT" and it["reason"] == "truncated" and abs(it["coverage"] - 6000 / 90685) < 0.02, it
    assert it["passed"] is False


@pytest.mark.parametrize("require,unrequired,absent", [
    ("user,reply", {"names", "args", "results"}, {"blank_step", "order"}),
    ("user,args,results,reply", {"names"}, {"blank_step"}),
])
def test_parts_not_required_stay_marked(tmp_path, require, unrequired, absent):
    # 6d: unrequired parts stay with required=false, passed=true; blank_step needs names, order names or results
    _, o, rep = _run("captures/inspect-default", tmp_path, "--require", require)
    marked = [i for i in rep["items"] if i["part"] in unrequired]
    assert marked and all(i["required"] is False and i["passed"] is True for i in marked), marked
    assert {i["part"] for i in marked} == unrequired
    assert not [i for i in rep["items"] if i["part"] in absent], rep["items"]
    assert rep["summary"]["not_required"] == len(marked)


def test_order_not_checked_without_names_or_results(tmp_path):
    c = CASES["captures/opik-trajectory"]
    run = read_run(c.run)
    p = pk.reorder(pk.Packet.load(c.packets[0]), run, *run.calls).write(tmp_path / "p")
    rep = need_report(check(c.run, [p], "--require", "user,args,reply", workdir=tmp_path))
    assert not [i for i in rep["items"] if i["part"] == "order"], rep["items"]


def test_arguments_of_a_missing_call_are_arg_missing(tmp_path):
    # 6h rule 1: the call is MISSING, so every argument is MISSING / arg_missing, short ones included
    _, _, rep = _run("captures/inspect-default", tmp_path)
    args = [i for i in rep["items"] if i["part"] == "args"]
    assert len(args) == 4 and all((i["level"], i["reason"]) == ("MISSING", "arg_missing") for i in args), args
    assert rep["summary"]["skipped"] == 0 and rep["skipped"] == []


def _schema():
    """Eng's published report schema: docs/report.schema.json next to the package's repo, or inside the package."""
    import pathlib

    import judgeproof

    pkg = pathlib.Path(judgeproof.__file__).resolve().parent
    for p in (pkg / "report.schema.json", pkg.parent.parent / "docs" / "report.schema.json"):
        if p.exists():
            return p
    pytest.fail(f"report.schema.json not found (looked in {pkg} and {pkg.parent.parent / 'docs'})", pytrace=False)


@pytest.mark.parametrize("case_id", SHAPE_CASES)
def test_report_matches_the_published_schema(case_id, tmp_path):
    import jsonschema

    _, _, rep = _run(case_id, tmp_path)
    schema = json.loads(_schema().read_text(encoding="utf-8"))
    jsonschema.validators.validator_for(schema).check_schema(schema)
    errors = sorted(jsonschema.validators.validator_for(schema)(schema).iter_errors(rep), key=lambda e: list(e.path))
    assert not errors, "\n".join(f"{list(e.path)}: {e.message}" for e in errors[:10])


def test_report_is_written_when_the_check_fails(tmp_path):
    c, o, rep = _run("captures/inspect-default", tmp_path)
    assert o.code == 1 and rep["passed"] is False


def test_report_is_plain_json(tmp_path):
    _, o, rep = _run("runs/anthropic-multilingual/judges/react-text", tmp_path)
    json.dumps(rep, allow_nan=False)  # no NaN/Infinity, serialisable as-is


# ---------------------------------------------------------------- #13 decision 10: whole labelled line
_LABEL_RUN = [{"role": "user", "content": "Where is my order HP-48213? It was due Monday."},
              {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                  "name": "lookup_order", "arguments": '{"order_id": "HP-48213"}'}}]},
              {"role": "tool", "tool_call_id": "c1", "content": '{"status": "held", "eta": "2026-11-18"}'},
              {"role": "assistant", "content": "Your order HP-48213 is held; the new ETA is 18 November."}]


@pytest.mark.parametrize("user_line,level,label", [
    ("GOAL: Where is my order HP-48213? It was due Monday.", "VERIFIED", "GOAL:"),
    ("goal: Where is my order HP-48213? It was due Monday.", "VERIFIED", "goal:"),       # case is ignored
    ("Question:\nWhere is my order HP-48213? It was due Monday.", "VERIFIED", "Question:"),  # label on the line before
    ("Customer said: Where is my order HP-48213? It was due Monday.", "FOUND_IN_TEXT", None),  # not on the list
    ("We were asked: Where is my order HP-48213? It was due Monday. Then we checked.", "FOUND_IN_TEXT", None),
], ids=["listed", "listed-lowercase", "listed-line-before", "unlisted-label", "inside-a-sentence"])
def test_user_message_on_a_labelled_line(tmp_path, user_line, level, label):
    r = tmp_path / "run.json"
    r.write_text(json.dumps(_LABEL_RUN))
    p = tmp_path / "p.txt"
    p.write_text(user_line + "\nAssistant: lookup_order(order_id='HP-48213')\n")
    it = next(i for i in need_report(check(r, [p], "--require", "user", workdir=tmp_path))["items"] if i["part"] == "user")
    assert it["level"] == level, it
    if label:
        assert it["found_in"]["extractor"] == "labelled" and label.lower() in it["found_in"]["path"].lower(), it


def test_short_message_on_a_labelled_line_is_found_in_text(tmp_path):
    # the 20-character floor: "Yes, please." is a whole line in too many places
    run = [{"role": "user", "content": "Yes, please."}, _LABEL_RUN[1], _LABEL_RUN[2],
           {"role": "assistant", "content": "Done: your order HP-48213 is held until 18 November."}]
    r = tmp_path / "run.json"
    r.write_text(json.dumps(run))
    p = tmp_path / "p.txt"
    p.write_text("User: Yes, please.\nAnswer: Done: your order HP-48213 is held until 18 November.\n")
    rep = need_report(check(r, [p], "--require", "user,reply", workdir=tmp_path))
    user = next(i for i in rep["items"] if i["part"] == "user")
    reply = next(i for i in rep["items"] if i["part"] == "reply")
    assert user["level"] == "FOUND_IN_TEXT", user
    assert reply["level"] == "VERIFIED" and "answer:" in reply["found_in"]["path"].lower(), reply
