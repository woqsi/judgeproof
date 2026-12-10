# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Settings (contract v3, plan 4.7): every setting changes the result as
documented, value equality rules, presets, precedence (flag > file > preset >
default), where the settings file is found, and bad settings exit 2."""
import json

import pytest

from .qa import packets as pk
from .qa.cli import check, judgeproof, need_report
from .qa.keys import all_cases
from .qa.runs import read_run

CASES = {c.id: c for c in all_cases()}


def _case(cid):
    c = CASES[cid]
    return c.run, c.packets


def _item(rep, part, tool=None, key=None):
    return next(i for i in rep["items"] if i["part"] == part and (tool is None or i["tool"] == tool)
                and (key is None or i["key"] == key))


def _text_found_case(tmp_path):
    """inspect-history with the task marker renamed to one that is not on the label list
    (#13 decision 10), so the user message is FOUND_IN_TEXT and `strict` must fail."""
    run, packets = _case("captures/inspect-history")
    data = json.loads(packets[0].read_text())
    text = data["messages"][0]["content"]
    assert "[BEGIN TASK (d6058e65)]" in text
    data["messages"][0]["content"] = text.replace("BEGIN TASK (d6058e65)", "BEGIN CONTEXT (d6058e65)").replace(
        "END TASK (d6058e65)", "END CONTEXT (d6058e65)")
    d = tmp_path / "text-found"
    d.mkdir(exist_ok=True)
    (d / "packet.json").write_text(json.dumps(data))
    return run, [d / "packet.json"]


def _toml(tmp_path, body, name="judgeproof.toml"):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return p


def _run_cfg(tmp_path, run, packets, body=None, *flags, cwd=None):
    extra = []
    if body is not None:
        extra = ["--config", _toml(tmp_path, body)]
    return check(run, packets, *extra, *flags, workdir=tmp_path, cwd=cwd or tmp_path)


@pytest.fixture
def cut60(tmp_path):
    """long-retrieval with its 90,685-character result cut to 60% in the judge prompt."""
    c = CASES["runs/long-retrieval/judges/react-full"]
    run = read_run(c.run)
    call = run.calls[0]
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, call, call.result[: int(len(call.result) * 0.6)])
    return c.run, [p.write(tmp_path / "cut60")]


def _small(tmp_path, result: dict, shown: dict, args=None, shown_args=None, name="case"):
    """A one-call run and a judge request that shows the call and a (maybe different) result as JSON."""
    args = args or {"order_id": "HP-48213"}
    shown_args = shown_args or args
    run = [{"role": "user", "content": "Where is my order?"},
           {"role": "assistant", "content": None, "tool_calls": [
               {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps(args)}}]},
           {"role": "tool", "tool_call_id": "c1", "name": "lookup_order", "content": json.dumps(result)},
           {"role": "assistant", "content": "It is on its way."}]
    packet = {"model": "judge", "messages": [
        {"role": "user", "content": "Where is my order?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": json.dumps(shown_args)}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps(shown)},
        {"role": "assistant", "content": "It is on its way."},
        {"role": "user", "content": "Grade the reply."}]}
    d = tmp_path / name
    d.mkdir()
    (d / "run.json").write_text(json.dumps(run))
    (d / "packet.json").write_text(json.dumps(packet))
    return d / "run.json", [d / "packet.json"]


# ---------------------------------------------------------------- each setting changes the result
def test_preset_strict_fails_text_only_finds(tmp_path):
    run, packets = _text_found_case(tmp_path)
    assert need_report(_run_cfg(tmp_path, run, packets))["passed"] is True
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npreset = "strict"\n'))
    assert rep["passed"] is False and rep["settings"]["preset"] == "strict"
    assert rep["settings"]["pass_levels"] == ["VERIFIED"] and "text" not in rep["settings"]["extractors"]
    assert _item(rep, "names", "lookup_order")["passed"] is True


def test_preset_lenient_passes_a_mostly_complete_result(tmp_path, cut60):
    run, packets = cut60
    assert need_report(_run_cfg(tmp_path, run, packets))["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npreset = "lenient"\n'))
    assert rep["passed"] is True, _item(rep, "results")
    assert rep["settings"]["min_result_coverage"] == 0.5 and "CUT" in rep["settings"]["pass_levels"]


def test_require(tmp_path):
    run, packets = _case("captures/inspect-default")
    assert need_report(_run_cfg(tmp_path, run, packets))["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nrequire = ["user", "reply"]\n'))
    assert rep["passed"] is True and sorted(rep["settings"]["require"]) == ["reply", "user"]


def test_pass_levels(tmp_path):
    run, packets = _text_found_case(tmp_path)
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npass_levels = ["VERIFIED"]\n'))
    assert rep["passed"] is False and _item(rep, "user")["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npass_levels = ["VERIFIED", "FOUND_IN_TEXT"]\n'))
    assert rep["passed"] is True


def test_min_result_coverage_below_one_passes_a_cut_on_its_own(tmp_path, cut60):
    # v3 decision 1: as in 0.1.x; coverage < 1.0 adds CUT to the effective pass_levels, shown in the report
    run, packets = cut60
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert (_item(rep, "results")["level"], _item(rep, "results")["reason"]) == ("CUT", "truncated")
    assert abs(_item(rep, "results")["coverage"] - 0.6) < 0.05 and rep["passed"] is False
    for cov, want in (("0.1", True), ("0.5", True), ("0.7", False)):
        rep = need_report(_run_cfg(tmp_path, run, packets, f"[input]\nmin_result_coverage = {cov}\n"))
        assert rep["passed"] is want, (cov, _item(rep, "results"))
        assert "CUT" in rep["settings"]["pass_levels"], rep["settings"]
    # CUT in pass_levels with the default threshold 1.0 still needs the whole result
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npass_levels = ["VERIFIED", "FOUND_IN_TEXT", "CUT"]\n'))
    assert rep["passed"] is False


@pytest.mark.parametrize("body,flags", [
    ('[input]\npreset = "strict"\nmin_result_coverage = 0.5\n', ()),
    (None, ("--preset", "strict", "--min-result-coverage", "0.5")),
    ('[input]\npass_levels = ["VERIFIED", "FOUND_IN_TEXT"]\nmin_result_coverage = 0.5\n', ()),
], ids=["strict-in-file", "strict-by-flags", "pass_levels-without-CUT-same-layer"])
def test_contradictory_coverage_settings_exit_2(tmp_path, cut60, body, flags):
    # v3 decision 1: never a silent no-op; the same-layer case names both keys
    _control(tmp_path, body='[input]\nmin_result_coverage = 0.5\n')
    run, packets = cut60
    o = _run_cfg(tmp_path, run, packets, body, *flags)
    assert o.code == 2 and not o.crash, o.explain()
    if body and "pass_levels" in body:
        said = o.stderr + o.stdout
        assert "pass_levels" in said and "min_result_coverage" in said, o.explain()


def test_coverage_flag_over_a_file_pass_levels_adds_cut(tmp_path, cut60):
    # different layers: the flag's coverage < 1.0 adds CUT on top of the file's pass_levels
    run, packets = cut60
    o = _run_cfg(tmp_path, run, packets, '[input]\npass_levels = ["VERIFIED", "FOUND_IN_TEXT"]\n',
                 "--min-result-coverage", "0.5")
    rep = need_report(o)
    assert o.code == 0 and rep["passed"] is True and "CUT" in rep["settings"]["pass_levels"]


def test_number_tolerance(tmp_path):
    run, packets = _small(tmp_path, {"temp_c": 21.5, "wind_kph": 14}, {"temp_c": 21.52, "wind_kph": 14})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "results")["level"] == "CHANGED" and rep["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, "[input]\nnumber_tolerance = 0.05\n"))
    assert rep["passed"] is True and rep["settings"]["number_tolerance"] == 0.05


def test_integer_and_float_forms_always_match(tmp_path):
    run, packets = _small(tmp_path, {"days_since": 45, "ratio": 2.0}, {"days_since": 45.0, "ratio": 2},
                          args={"limit": 3}, shown_args={"limit": 3.0})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "results")["level"] == "VERIFIED" and _item(rep, "args", key="limit")["level"] == "VERIFIED"
    assert rep["passed"] is True


def test_number_as_string_matches(tmp_path):
    # plan 0.2.0 item 4: 45 = "45"
    run, packets = _small(tmp_path, {"days_since": 45}, {"days_since": "45"}, args={"limit": 3}, shown_args={"limit": "3"})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert rep["passed"] is True, rep["items"]


def test_booleans_as_strings_match(tmp_path):
    # v2 6g: true = "true"
    run, packets = _small(tmp_path, {"paid": True, "status": "ok"}, {"paid": "true", "status": "ok"},
                          args={"order_id": "HP-48213", "notify": False},
                          shown_args={"order_id": "HP-48213", "notify": "false"})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert rep["passed"] is True, rep["items"]


def test_float_noise_always_matches(tmp_path):
    # v2 6g: within 1e-9 relative, even with number_tolerance 0
    run, packets = _small(tmp_path, {"total": 0.3, "status": "ok"}, {"total": 0.1 + 0.2, "status": "ok"})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "results")["level"] == "VERIFIED" and rep["passed"] is True


def test_case_sensitive(tmp_path):
    run, packets = _small(tmp_path, {"carrier": "UPS", "status": "delayed"}, {"carrier": "ups", "status": "delayed"})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "results")["level"] == "CHANGED" and rep["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, "[input]\ncase_sensitive = false\n"))
    assert rep["passed"] is True and rep["settings"]["case_sensitive"] is False


# v3 6g: ids and ZIP codes. (run value, value the judge got, settings, should they match)
EQUALITY = [
    (12345678901234567, 12345678901234568, "", False),  # no relative noise between integers
    (1000000000, 1000000001, "", False),
    (0.3, 0.30000000000000004, "", True),  # float noise
    ("02139", 2139, "", False),  # not a canonical numeral
    ("45", 45, "", True),
    (45, "45", "", True),
    ("+45", 45, "", False),
    ("45.0", "45", "", False),  # two strings compare as strings
    (45.0, "45", "", True),
    ("48213", "48214", "number_tolerance = 1.0\n", False),  # tolerance is for JSON numbers only
    (48213, 48214, "number_tolerance = 1.0\n", True),
    (True, "true", "", True),
]


@pytest.mark.parametrize("run_value,shown,body,match", EQUALITY,
                         ids=[f"{a!r}-vs-{b!r}{'-tol' if c else ''}" for a, b, c, _ in EQUALITY])
def test_value_equality(tmp_path, run_value, shown, body, match):
    run, packets = _small(tmp_path, {"status": "ok", "value": run_value}, {"status": "ok", "value": shown},
                          args={"order_id": "HP-48213", "ref": run_value}, shown_args={"order_id": "HP-48213", "ref": shown})
    rep = need_report(_run_cfg(tmp_path, run, packets, "[input]\n" + body))
    res, arg = _item(rep, "results"), _item(rep, "args", key="ref")
    if match:
        assert res["level"] == "VERIFIED" and arg["level"] == "VERIFIED", (res, arg)
    else:
        assert res["level"] == "CHANGED" and arg["level"] == "CHANGED", (res, arg)
        assert rep["passed"] is False


def test_tool_names_always_match_exactly(tmp_path):
    # v2 6g: case_sensitive applies to values only
    run, packets = _small(tmp_path, {"status": "ok", "eta": "2026-11-18"}, {"status": "ok", "eta": "2026-11-18"})
    packet = json.loads(packets[0].read_text())
    packet["messages"][1]["tool_calls"][0]["function"]["name"] = "Lookup_Order"
    packets[0].write_text(json.dumps(packet))
    rep = need_report(_run_cfg(tmp_path, run, packets, "[input]\ncase_sensitive = false\n"))
    assert _item(rep, "names")["level"] != "VERIFIED" and rep["passed"] is False


def test_ignore_fields_for_results_and_arguments(tmp_path):
    res = {"status": "ok", "timestamp": "2026-11-28T10:00:00Z"}
    shown = {"status": "ok", "timestamp": "2026-11-29T08:00:00Z"}
    args = {"order_id": "HP-48213", "request_id": "req_1"}
    shown_args = {"order_id": "HP-48213", "request_id": "req_2"}
    run, packets = _small(tmp_path, res, shown, args, shown_args)
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "results")["level"] == "CHANGED" and _item(rep, "args", key="request_id")["level"] == "CHANGED"
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nignore_fields = ["timestamp", "request_id"]\n'))
    assert rep["passed"] is True, rep["items"]
    assert _item(rep, "args", key="order_id")["level"] == "VERIFIED"


def test_ignore_fields_match_names_at_any_depth(tmp_path):
    res = {"status": "ok", "meta": {"timestamp": "2026-11-28T10:00:00Z", "region": "us-west"}}
    shown = {"status": "ok", "meta": {"timestamp": "2026-11-29T08:00:00Z", "region": "us-west"}}
    run, packets = _small(tmp_path, res, shown)
    assert need_report(_run_cfg(tmp_path, run, packets))["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nignore_fields = ["timestamp"]\n'))
    assert rep["passed"] is True, rep["items"]


def test_redaction_markers(tmp_path):
    run, packets = _small(tmp_path, {"status": "ok", "email": "pat@example.com"}, {"status": "ok", "email": "[REDACTED]"})
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "results")["level"] == "CHANGED" and rep["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nredaction_markers = ["[REDACTED]"]\n'))
    assert rep["passed"] is True
    # v3 6f: still CHANGED (the judge didn't see it), reason redacted, passed because the marker is allowed
    it = _item(rep, "results")
    assert (it["level"], it["reason"], it["passed"]) == ("CHANGED", "redacted", True), it
    # a marker not in the list still counts as a change
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nredaction_markers = ["***"]\n'))
    assert rep["passed"] is False


def test_whole_result_or_args_object_redacted_fails(tmp_path):
    # v3 6f: leaf values only
    body = '[input]\nredaction_markers = ["[REDACTED]"]\n'
    run, packets = _small(tmp_path, {"status": "ok", "email": "pat@example.com"}, {"status": "ok"}, name="whole")
    packet = json.loads(packets[0].read_text())
    packet["messages"][2]["content"] = "[REDACTED]"
    packets[0].write_text(json.dumps(packet))
    rep = need_report(_run_cfg(tmp_path, run, packets, body))
    assert _item(rep, "results")["passed"] is False and rep["passed"] is False
    run, packets = _small(tmp_path, {"status": "ok"}, {"status": "ok"}, name="args")
    packet = json.loads(packets[0].read_text())
    packet["messages"][1]["tool_calls"][0]["function"]["arguments"] = "[REDACTED]"
    packets[0].write_text(json.dumps(packet))
    rep = need_report(_run_cfg(tmp_path, run, packets, body))
    assert _item(rep, "args", key="order_id")["passed"] is False and rep["passed"] is False


def test_partial_mask_is_not_a_redaction(tmp_path):
    # 6f: only a whole value equal to a marker counts
    run, packets = _small(tmp_path, {"status": "ok", "email": "pat@example.com"}, {"status": "ok", "email": "pat@****"},
                          args={"order_id": "HP-48213"}, shown_args={"order_id": "HP-****"})
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nredaction_markers = ["****"]\n'))
    assert _item(rep, "results")["level"] == "CHANGED" and _item(rep, "args", key="order_id")["level"] == "CHANGED"
    assert rep["passed"] is False


def test_extractors(tmp_path):
    run, packets = _case("captures/inspect-history")
    rep = need_report(_run_cfg(tmp_path, run, packets))
    assert _item(rep, "names", "lookup_order")["found_in"]["extractor"] == "call_syntax"
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nextractors = ["native", "json", "labelled", "text"]\n'))
    names = [i for i in rep["items"] if i["part"] in ("names", "args")]
    assert names and all((i["found_in"] or {}).get("extractor") != "call_syntax" for i in names), names
    assert all(i["level"] in ("FOUND_IN_TEXT", "MISSING") for i in names), names


def test_extractors_without_text(tmp_path):
    run, packets = _text_found_case(tmp_path)
    body = '[input]\nextractors = ["native", "json", "call_syntax", "labelled"]\n'
    rep = need_report(_run_cfg(tmp_path, run, packets, body))
    assert all(i["level"] != "FOUND_IN_TEXT" and (i["found_in"] or {}).get("extractor") != "text"
               for i in rep["items"]), rep["items"]
    assert _item(rep, "user")["level"] == "MISSING"


def test_text_min_value_length(tmp_path):
    run = [{"role": "user", "content": "Which promo codes apply to my cart?"},
           {"role": "assistant", "content": None, "tool_calls": [
               {"id": "c1", "type": "function", "function": {"name": "list_codes", "arguments": '{"cart": "CART-5521"}'}}]},
           {"role": "tool", "tool_call_id": "c1", "name": "list_codes", "content": '["QX", "ZK"]'},
           {"role": "assistant", "content": "Two codes apply to your cart."}]
    prompt = ("User: Which promo codes apply to my cart?\nlist_codes(cart='CART-5521')\n"
              "The codes that came back were QX and ZK.\nReply: Two codes apply to your cart.\n")
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "packet.txt").write_text(prompt)
    r, p = tmp_path / "run.json", [tmp_path / "packet.txt"]
    rep = need_report(_run_cfg(tmp_path, r, p))
    # values shorter than 3 are not searched on their own, so the result is not found by text search
    res = [i for i in rep["items"] if i["part"] == "results"]
    assert all(i["level"] != "FOUND_IN_TEXT" and i["passed"] is False for i in res), res
    rep = need_report(_run_cfg(tmp_path, r, p, "[input]\ntext_min_value_length = 2\n"))
    assert _item(rep, "results")["level"] == "FOUND_IN_TEXT" and rep["settings"]["text_min_value_length"] == 2


# ---------------------------------------------------------------- presets
@pytest.mark.parametrize("preset,levels,text,cov", [
    ("strict", ["VERIFIED"], False, 1.0),
    ("default", ["VERIFIED", "FOUND_IN_TEXT"], True, 1.0),
    ("lenient", ["VERIFIED", "FOUND_IN_TEXT", "CUT"], True, 0.5),
])
def test_preset_values(tmp_path, preset, levels, text, cov):
    run, packets = _case("captures/inspect-history")
    rep = need_report(check(run, packets, "--preset", preset, workdir=tmp_path, cwd=tmp_path))
    s = rep["settings"]
    assert s["preset"] == preset and sorted(s["pass_levels"]) == sorted(levels)
    assert ("text" in s["extractors"]) is text and s["min_result_coverage"] == cov


# ---------------------------------------------------------------- precedence: flag > file > preset > default
def test_preset_beats_default(tmp_path):
    run, packets = _text_found_case(tmp_path)
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npreset = "strict"\n'))
    assert rep["settings"]["pass_levels"] == ["VERIFIED"] and rep["passed"] is False


def test_file_beats_preset(tmp_path):
    run, packets = _text_found_case(tmp_path)
    rep = need_report(_run_cfg(tmp_path, run, packets,
                               '[input]\npreset = "strict"\npass_levels = ["VERIFIED", "FOUND_IN_TEXT"]\n'
                               'extractors = ["native", "json", "call_syntax", "labelled", "text"]\n'))
    assert sorted(rep["settings"]["pass_levels"]) == ["FOUND_IN_TEXT", "VERIFIED"] and rep["passed"] is True


def test_file_value_beats_a_preset_chosen_by_flag(tmp_path, cut60):
    # --preset picks the preset; values set in the file still outrank the preset's values
    run, packets = cut60
    rep = need_report(_run_cfg(tmp_path, run, packets, "[input]\nmin_result_coverage = 1.0\n", "--preset", "lenient"))
    assert rep["settings"]["preset"] == "lenient" and "CUT" in rep["settings"]["pass_levels"]
    assert rep["settings"]["min_result_coverage"] == 1.0 and rep["passed"] is False


def test_flag_beats_file(tmp_path, cut60):
    run, packets = cut60
    body = '[input]\npreset = "lenient"\nmin_result_coverage = 0.9\n'
    assert need_report(_run_cfg(tmp_path, run, packets, body))["passed"] is False
    rep = need_report(_run_cfg(tmp_path, run, packets, body, "--min-result-coverage", "0.5"))
    assert rep["settings"]["min_result_coverage"] == 0.5 and rep["passed"] is True


def test_preset_flag_beats_preset_in_file(tmp_path):
    run, packets = _text_found_case(tmp_path)
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\npreset = "strict"\n', "--preset", "default"))
    assert rep["settings"]["preset"] == "default" and rep["passed"] is True


def test_require_flag_beats_file(tmp_path):
    run, packets = _case("captures/inspect-default")
    rep = need_report(_run_cfg(tmp_path, run, packets, '[input]\nrequire = ["names"]\n', "--require", "user,reply"))
    assert sorted(rep["settings"]["require"]) == ["reply", "user"] and rep["passed"] is True


# ---------------------------------------------------------------- where the settings come from
def test_judgeproof_toml_in_the_current_folder(tmp_path):
    run, packets = _text_found_case(tmp_path)
    _toml(tmp_path, '[input]\npreset = "strict"\n')
    rep = need_report(check(run, packets, workdir=tmp_path / "out", cwd=tmp_path))
    assert rep["settings"]["preset"] == "strict" and rep["passed"] is False


def test_tool_judgeproof_in_pyproject(tmp_path):
    run, packets = _text_found_case(tmp_path)
    _toml(tmp_path, '[project]\nname = "x"\n\n[tool.judgeproof.input]\npreset = "strict"\n', "pyproject.toml")
    rep = need_report(check(run, packets, workdir=tmp_path / "out", cwd=tmp_path))
    assert rep["settings"]["preset"] == "strict" and rep["passed"] is False


def test_no_settings_file_means_defaults(tmp_path):
    run, packets = _text_found_case(tmp_path)
    rep = need_report(check(run, packets, workdir=tmp_path / "out", cwd=tmp_path))
    assert rep["settings"]["preset"] == "default" and rep["passed"] is True


def test_judgeproof_toml_wins_over_pyproject(tmp_path):
    run, packets = _case("captures/inspect-history")
    _toml(tmp_path, '[input]\npreset = "strict"\n')
    _toml(tmp_path, '[tool.judgeproof.input]\npreset = "lenient"\n', "pyproject.toml")
    rep = need_report(check(run, packets, workdir=tmp_path / "out", cwd=tmp_path))
    assert rep["settings"]["preset"] == "strict"


def test_run_format(tmp_path):
    c = CASES["runs/anthropic-multilingual/judges/native-anthropic"]
    rep = need_report(check(c.run, c.packets, workdir=tmp_path, cwd=tmp_path))
    assert rep["settings"]["run_format"] == "auto" and rep["run"]["format"] == "anthropic_messages"
    rep = need_report(_run_cfg(tmp_path, c.run, c.packets, '[input]\nrun_format = "anthropic_messages"\n'))
    assert rep["settings"]["run_format"] == "anthropic_messages" and rep["passed"] is True
    o = check(c.run, c.packets, "--run-format", "anthropic_messages", workdir=tmp_path, cwd=tmp_path)
    assert need_report(o)["passed"] is True and o.code == 0


@pytest.mark.parametrize("case_id,forced", [
    ("runs/anthropic-multilingual/judges/native-anthropic", "openai_chat"),
    ("captures/inspect-history", "anthropic_messages"),
])
def test_wrong_run_format_override_exits_2(tmp_path, case_id, forced):
    # v3 decision 3: a forced reader that reads 0 calls while the other finds some is an error, not a vacuous pass
    c = CASES[case_id]
    _control(tmp_path, "--run-format", "openai_chat")
    o = check(c.run, c.packets, "--run-format", forced, workdir=tmp_path, cwd=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()
    o = _run_cfg(tmp_path, c.run, c.packets, f'[input]\nrun_format = "{forced}"\n')
    assert o.code == 2 and not o.crash, o.explain()


def test_auto_mode_with_tool_blocks_but_no_calls_read_exits_2(tmp_path):
    # v3 decision 3: tool activity in a shape neither reader understands (OpenAI Responses items) must not read as 0 calls
    c = CASES["captures/inspect-history"]
    _control(tmp_path)
    run = [{"role": "user", "content": "Where is my order HP-48213?"},
           {"type": "function_call", "call_id": "c1", "name": "lookup_order", "arguments": '{"order_id": "HP-48213"}'},
           {"type": "function_call_output", "call_id": "c1", "output": '{"status": "delayed"}'},
           {"role": "assistant", "content": "It is delayed."}]
    (tmp_path / "run.json").write_text(json.dumps(run))
    o = check(tmp_path / "run.json", c.packets, workdir=tmp_path, cwd=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()
    # phase 2 find: read as 0 calls, a judge that saw only the question and answer passed with exit 0
    (tmp_path / "p.txt").write_text("User: Where is my order HP-48213?\nReply: It is delayed.\n")
    o = check(tmp_path / "run.json", [tmp_path / "p.txt"], workdir=tmp_path, cwd=tmp_path)
    assert o.code == 2 and not o.crash, "vacuous pass: the run's tool call was never read\n" + o.explain()


def test_run_without_tool_calls_is_fine(tmp_path):
    run = [{"role": "user", "content": "What are your opening hours?"},
           {"role": "assistant", "content": "We are open from 6 a.m. to 6 p.m. Pacific time."}]
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "p.json").write_text(json.dumps({"model": "judge", "messages": [
        {"role": "user", "content": "Question: What are your opening hours?\n"
                                    "Answer: We are open from 6 a.m. to 6 p.m. Pacific time.\nGrade it."}]}))
    o = check(tmp_path / "run.json", [tmp_path / "p.json"], workdir=tmp_path, cwd=tmp_path)
    rep = need_report(o)
    assert o.code == 0 and rep["passed"] is True
    assert not [i for i in rep["items"] if i["part"] in ("names", "args", "results", "blank_step")]


def test_unknown_run_format_flag_exits_2(tmp_path):
    c = CASES["runs/anthropic-multilingual/judges/native-anthropic"]
    _control(tmp_path, "--run-format", "openai_chat")
    o = check(c.run, c.packets, "--run-format", "gemini", workdir=tmp_path, cwd=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()


def test_config_flag_reads_a_file_elsewhere(tmp_path):
    run, packets = _case("captures/inspect-history")
    other = tmp_path / "conf"
    other.mkdir()
    cfg = _toml(other, '[input]\npreset = "strict"\n', "settings.toml")
    rep = need_report(check(run, packets, "--config", cfg, workdir=tmp_path / "out", cwd=tmp_path))
    assert rep["settings"]["preset"] == "strict"


# ---------------------------------------------------------------- bad settings exit 2
def _control(tmp_path, *flags, body=None, pyproject=None):
    """The same command with valid settings runs and writes a report, so an
    exit 2 below comes from the bad setting and not from an unsupported flag."""
    run, packets = _case("captures/inspect-history")
    d = tmp_path / "control"
    d.mkdir(exist_ok=True)
    if pyproject is not None:
        _toml(d, pyproject, "pyproject.toml")
    extra = ["--config", _toml(d, body)] if body is not None else []
    o = check(run, packets, *extra, *flags, workdir=d / "out", cwd=d)
    assert o.code in (0, 1) and o.report is not None, "control run with valid settings failed:\n" + o.explain()


@pytest.mark.parametrize("body", [
    "[input]\npass_level = [\"VERIFIED\"]\n",  # typo of pass_levels
    "[input]\npreset = \"strict\"\nmin_coverage = 0.5\n",
    "[inputs]\npreset = \"strict\"\n",  # unknown table
    "[input]\npreset = \"paranoid\"\n",  # unknown preset
    "[input]\npass_levels = [\"VERIFIED\", \"PROBABLY\"]\n",  # unknown level
    "[input]\nextractors = [\"native\", \"regex\"]\n",  # unknown extractor
    "[input]\nrequire = [\"user\", \"vibes\"]\n",  # unknown part
    "[input]\nnumber_tolerance = \"small\"\n",  # wrong type
    "[input]\ncase_sensitive = \"yes\"\n",
    "[input\npreset = \"strict\"\n",  # not TOML
    "[input]\ntext_fallback = false\n",  # removed in contract v2
    "[input]\nmin_lone_value = 2\n",  # renamed text_min_value_length in v2
    "[input]\nrun_format = \"gemini\"\n",  # not a run format
    "[input]\nredaction_markers = [\"[REDACTED]\", \"\"]\n",  # an empty marker (v3 6f)
], ids=["typo-key", "unknown-key", "unknown-table", "unknown-preset", "unknown-level", "unknown-extractor",
        "unknown-part", "wrong-type-number", "wrong-type-bool", "malformed-toml", "removed-text_fallback",
        "renamed-min_lone_value", "unknown-run_format", "empty-redaction-marker"])
def test_bad_settings_file_exits_2(tmp_path, body):
    run, packets = _case("captures/inspect-history")
    _control(tmp_path, body='[input]\npreset = "strict"\npass_levels = ["VERIFIED"]\n')
    o = _run_cfg(tmp_path, run, packets, body)
    assert o.code == 2 and not o.crash, o.explain()


def test_unknown_key_names_the_closest_valid_one(tmp_path):
    # contract: the message names the bad key and the closest valid one (PRODUCT 2.2 #6)
    run, packets = _case("captures/inspect-history")
    o = _run_cfg(tmp_path, run, packets, '[input]\npass_level = ["VERIFIED"]\n')
    said = o.stderr + o.stdout
    assert o.code == 2 and "pass_level" in said and "pass_levels" in said, o.explain()


def test_unknown_key_in_pyproject_exits_2(tmp_path):
    run, packets = _case("captures/inspect-history")
    _control(tmp_path, pyproject='[tool.judgeproof.input]\npreset = "strict"\n')
    _toml(tmp_path, '[tool.judgeproof.input]\npresett = "strict"\n', "pyproject.toml")
    o = check(run, packets, workdir=tmp_path / "out", cwd=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()


def test_unknown_preset_flag_exits_2(tmp_path):
    run, packets = _case("captures/inspect-history")
    _control(tmp_path, "--preset", "strict")
    o = check(run, packets, "--preset", "paranoid", workdir=tmp_path, cwd=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()


def test_unreadable_config_exits_2(tmp_path):
    run, packets = _case("captures/inspect-history")
    _control(tmp_path, body="[input]\n")
    o = check(run, packets, "--config", tmp_path / "nope.toml", workdir=tmp_path, cwd=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()


def test_bad_input_exits_2_without_a_crash(tmp_path):
    run, packets = _case("captures/inspect-history")
    (tmp_path / "bad.json").write_text('{"not": "messages"}')
    for argv in (["input", "check", "--run", tmp_path / "bad.json", "--packet", packets[0]],
                 ["input", "check", "--run", run, "--packet", tmp_path / "missing.json"],
                 ["input", "check", "--run", run, "--packet", packets[0], "--require", "user,vibes"]):
        o = judgeproof(*argv, cwd=tmp_path)
        assert o.code == 2 and not o.crash, o.explain()
