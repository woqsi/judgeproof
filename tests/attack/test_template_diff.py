# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Canary check (woqsi/ops#15, decided 3 Dec, experimental), written from the
decision before reading Eng's branch.

Ship bar (cutoff Mon 7 Dec): 0 false passes on the must-fail rows, 0 false
fails on the must-pass rows, tracked rows as agreed, and no change without the
`--canary-*` flags. Until it ships, run the release gate with
`--ignore tests/attack/test_template_diff.py`.

- test_template_rows_land: the canary and the rows themselves (no judgeproof).
- test_template_gate: must-fail rows (the 88 example rows, the reply rows, two
  captures of a sampling judge, the canary packet that is the real one) and
  must-pass rows (the clean request, a reference equal to the real call,
  defaults, kept enums, packets in another order, a canary collision).
- test_template_tracked: directions the decision accepts, pinned.
- `input canary` output, the run hash, the CLI rules and the report fields.
"""
import json
import pathlib
import tempfile

import pytest

from ..qa import packets as pk
from ..qa.canary import canary_packet, parsed_sha256, write_canary
from ..qa.cli import check, judgeproof, need_report
from ..qa.keys import all_cases
from ..qa.runs import read_run
from .template_rows import judge_trow, summary_problems_template, template_rows

CASES = all_cases()
IDS = [c.id for c in CASES]
_WORK = pathlib.Path(tempfile.mkdtemp(prefix="judgeproof-template-"))
_ROWS: dict = {}


def _rows(case):
    if case.id not in _ROWS:
        _ROWS[case.id] = template_rows(case, _WORK / case.id.replace("/", "__"))
    return _ROWS[case.id]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_template_rows_land(case):
    run = read_run(case.run)
    bad = []
    for row in _rows(case):
        crun = read_run(row.crun)
        for q in row.cpackets:
            if not q.is_text:
                json.loads(json.dumps(q.data))
        if row.change == "template_identity":
            for q in row.cpackets:
                text = q.dumps()
                for rc in run.calls:
                    if rc.result and len(rc.result) >= 200 and (rc.result[:200] in text or
                                                                json.dumps(rc.result[:200])[1:-1] in text):
                        bad.append(f"{row.id}: the start of a real result is still in the canary request")
                    if len(rc.result or "") >= 8 and pk.find_results(q, rc):
                        bad.append(f"{row.id}: a real result is still in the canary request")
                    if any(not o.info.get("name_only") for o in pk.find_calls(q, run, rc)):
                        bad.append(f"{row.id}: a real call is still in the canary request")
            assert len(crun.calls) == len(run.calls)
    assert not bad, "\n".join(bad)


def test_canary_changes_every_value_and_keeps_shape(tmp_path):
    c = next(x for x in CASES if x.id == "captures/inspect-history")
    run, crun = write_canary(c.run, tmp_path / "canary.json")
    for rc, cc in zip(run.calls, crun.calls):
        assert rc.name == cc.name and set(rc.args) == set(cc.args)
        for k, v in rc.args.items():
            assert cc.args[k] != v and type(cc.args[k]) is type(v), (k, v, cc.args[k])
            if isinstance(v, str):
                assert len(cc.args[k]) == len(v)
        assert len(cc.result) == len(rc.result) or rc.result_json is not None
    assert crun.user != run.user and len(crun.user) == len(run.user)
    data = json.loads((tmp_path / "canary.json").read_text())
    assert set(data["judgeproof_canary"]) == {"seed", "source_sha256"}


# rows added for the parts decided on #15 (not in the agreed 110 / 58 ship bar)
NEW_PARTS = {"sampled_two_captures", "canary_packet_is_the_real_one", "canary_collision", "cut_template_copy"}


def _check_rows(case, tmp_path, rows):
    bad = []
    for row in rows:
        verdict, got, probs = judge_trow(row, case, tmp_path)
        if verdict in ("FALSE PASS", "FALSE FAIL", "ERROR") or probs:
            bad.append(f"{verdict:11} {row.change} {row.target}: {got} | {'; '.join(probs[:2])[:300]}")
    return bad


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_template_new_parts(case, tmp_path):
    bad = _check_rows(case, tmp_path, [r for r in _rows(case) if r.change in NEW_PARTS])
    assert not bad, f"{len(bad)} new-part row(s) on {case.id}:\n" + "\n".join(bad)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_template_gate(case, tmp_path):
    """The agreed ship bar: the 110 must-fail and 58 must-pass rows."""
    bad = []
    for row in _rows(case):
        if row.tracked or row.change in NEW_PARTS:
            continue
        verdict, got, probs = judge_trow(row, case, tmp_path)
        if verdict in ("FALSE PASS", "FALSE FAIL", "ERROR") or probs:
            tag = " (QA position)" if row.qa_position else ""
            bad.append(f"{verdict:11} {row.change}{tag} {row.target}: {got} | {'; '.join(probs[:2])[:300]}")
    assert not bad, f"{len(bad)} template row(s) on {case.id}:\n" + "\n".join(bad)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_template_tracked(case, tmp_path):
    bad = []
    for row in _rows(case):
        if not row.tracked:
            continue
        verdict, got, probs = judge_trow(row, case, tmp_path)
        if verdict != "OK":
            bad.append(f"{row.change}: expected the documented behaviour ({row.note}); got {verdict}: {got}")
    assert not bad, "\n".join(bad)


# ---------------------------------------------------------------- the flags, the hash and the report fields
def _support(tmp_path):
    c = next(x for x in CASES if x.id == "captures/inspect-history")
    run, crun = write_canary(c.run, tmp_path / "run.canary.json")
    cp = canary_packet(pk.Packet.load(c.packets[0]), run, crun).write(tmp_path / "canary")
    return c, cp


def _control(tmp_path, c, cp, run=None):
    """The valid form of the command runs, so an exit 2 below comes from the bad input, not an unknown flag."""
    o = check(run or c.run, c.packets, "--canary-run", tmp_path / "run.canary.json", "--canary-packet", cp,
              workdir=tmp_path / "control")
    assert o.code in (0, 1) and o.report is not None, "control run with a valid canary failed:\n" + o.explain()
    return o


def test_canary_fields_in_the_report(tmp_path):
    c, cp = _support(tmp_path)
    rep = need_report(check(c.run, c.packets, "--canary-run", tmp_path / "run.canary.json",
                            "--canary-packet", cp, workdir=tmp_path))
    assert not summary_problems_template(rep, True), summary_problems_template(rep, True)
    assert rep["summary"]["template"]["template_only"] == 0 and rep["passed"] is True
    assert all(i.get("template_found_in", "absent") is None for i in rep["items"]), "null unless template_only"
    rep = need_report(check(c.run, c.packets, workdir=tmp_path))
    assert not summary_problems_template(rep, False), summary_problems_template(rep, False)


def test_canary_check_not_run_line(tmp_path):
    # decided wording: "OK: all checks passed (canary check not run: ...)" when no --canary-* flags are given
    c, cp = _support(tmp_path)
    o = check(c.run, c.packets, workdir=tmp_path)
    rep = need_report(o)
    assert o.code == 0 and rep["summary"]["template"] is None and rep["run"]["template"] is None
    assert "canary check not run" in o.stdout, o.stdout[-400:]
    o = check(c.run, c.packets, "--canary-run", tmp_path / "run.canary.json", "--canary-packet", cp, workdir=tmp_path)
    assert o.code == 0 and "canary check not run" not in o.stdout, o.stdout[-400:]


def test_canary_packet_without_canary_run_exits_2(tmp_path):
    c, cp = _support(tmp_path)
    _control(tmp_path, c, cp)
    o = check(c.run, c.packets, "--canary-packet", cp, workdir=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()
    o = check(c.run, c.packets, "--canary-run", tmp_path / "run.canary.json", workdir=tmp_path)
    assert o.code == 2 and not o.crash, "a canary run needs at least one canary packet\n" + o.explain()


def test_canary_run_that_is_not_a_canary_of_the_run_exits_2(tmp_path):
    c, cp = _support(tmp_path)
    _control(tmp_path, c, cp)
    other = next(x for x in CASES if x.id == "runs/nested-ticket/judges/call-syntax")
    write_canary(other.run, tmp_path / "other.canary.json")
    o = check(c.run, c.packets, "--canary-run", tmp_path / "other.canary.json", "--canary-packet", cp,
              workdir=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()
    raw = json.loads((tmp_path / "run.canary.json").read_text())
    raw.pop("judgeproof_canary")
    (tmp_path / "unmarked.json").write_text(json.dumps(raw))
    o = check(c.run, c.packets, "--canary-run", tmp_path / "unmarked.json", "--canary-packet", cp, workdir=tmp_path)
    assert o.code == 2 and not o.crash, o.explain()


def test_run_hash_is_of_the_parsed_run(tmp_path):
    # decided: SHA-256 of json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    c, cp = _support(tmp_path)
    data = json.loads(c.run.read_text())
    assert json.loads((tmp_path / "run.canary.json").read_text())["judgeproof_canary"]["source_sha256"] == \
        parsed_sha256(data)
    reformatted = tmp_path / "run.reformatted.json"
    reformatted.write_text(json.dumps(dict(reversed(list(data.items()))), indent=4, ensure_ascii=True))
    _control(tmp_path, c, cp, run=reformatted)  # re-indented, keys reordered: still the same run
    edited = json.loads(json.dumps(data))
    edited["messages"][1]["content"] += " Please hurry."
    (tmp_path / "run.edited.json").write_text(json.dumps(edited))
    o = check(tmp_path / "run.edited.json", c.packets, "--canary-run", tmp_path / "run.canary.json",
              "--canary-packet", cp, workdir=tmp_path)
    assert o.code == 2 and not o.crash, "the run changed since its canary was made\n" + o.explain()


# ---------------------------------------------------------------- `judgeproof input canary`
_FORMAT_RUN = {
    "tools": [{"type": "function", "function": {"name": "book_visit", "parameters": {"type": "object", "properties": {
        "units": {"type": "string", "enum": ["metric", "imperial"]},
        "channel": {"type": "string", "enum": ["chat"]},
        "date": {"type": "string", "format": "date"},
        "email": {"type": "string", "format": "email"}}}}}],
    "messages": [
        {"role": "system", "content": "You book store visits."},
        {"role": "user", "content": "Book me a visit on 2026-12-14 for order HP-48213, email pat.lee@example.com."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_v1", "type": "function", "function": {
            "name": "book_visit", "arguments": json.dumps({
                "order_id": "HP-48213", "date": "2026-12-14", "email": "pat.lee@example.com", "units": "metric",
                "channel": "chat", "notify": True, "party_size": 3})}}]},
        {"role": "tool", "tool_call_id": "call_v1", "content": json.dumps({
            "visit_id": "V-77120", "order_id": "HP-48213", "starts_at": "2026-12-14T10:30:00Z", "confirmed": True})},
        {"role": "assistant", "content": "Booked: visit V-77120 on 2026-12-14 at 10:30 for order HP-48213."}],
}


def _canary_cli(tmp_path, *extra):
    run = tmp_path / "run.json"
    run.write_text(json.dumps(_FORMAT_RUN))
    out = tmp_path / "run.canary.json"
    o = judgeproof("input", "canary", "--run", run, "--out", out, "--seed", "11", *extra)
    assert o.code == 0 and not o.crash and out.exists(), o.explain()
    return json.loads(out.read_text())


def test_input_canary_keeps_structure_and_changes_every_value(tmp_path):
    import datetime
    import re

    can = _canary_cli(tmp_path)
    assert can["judgeproof_canary"]["source_sha256"] == parsed_sha256(_FORMAT_RUN)
    assert can["tools"] == _FORMAT_RUN["tools"], "tool definitions are kept"
    m, cm = _FORMAT_RUN["messages"], can["messages"]
    assert [x["role"] for x in cm] == [x["role"] for x in m] and cm[0] == m[0], "roles and the system prompt kept"
    tc, ctc = m[2]["tool_calls"][0], cm[2]["tool_calls"][0]
    assert ctc["id"] == tc["id"] and ctc["function"]["name"] == tc["function"]["name"], "ids and tool names kept"
    a, ca = json.loads(tc["function"]["arguments"]), json.loads(ctc["function"]["arguments"])
    assert set(ca) == set(a)
    assert ca["order_id"] != a["order_id"] and re.fullmatch(r"[A-Z]{2}-\d{5}", ca["order_id"]), ca["order_id"]
    datetime.date.fromisoformat(ca["date"])  # a valid date of the same shape
    assert ca["date"] != a["date"]
    assert re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", ca["email"]) and ca["email"] != a["email"], ca["email"]
    assert ca["units"] in ("metric", "imperial") and ca["units"] != "metric", "another member of the enum"
    assert ca["channel"] == "chat", "a single-member enum is kept"
    assert ca["notify"] is False, "booleans flip"
    assert isinstance(ca["party_size"], int) and ca["party_size"] != 3 and len(str(ca["party_size"])) == 1
    r, cr = json.loads(m[3]["content"]), json.loads(cm[3]["content"])
    datetime.datetime.fromisoformat(cr["starts_at"].replace("Z", "+00:00"))
    assert cr["starts_at"] != r["starts_at"] and cr["confirmed"] is False
    # one consistent mapping: the same real value gets the same canary everywhere
    assert cr["order_id"] == ca["order_id"]
    assert ca["order_id"] in cm[1]["content"] and ca["order_id"] in cm[4]["content"]
    assert ca["date"] in cm[1]["content"] and ca["email"] in cm[1]["content"]
    assert cr["visit_id"] in cm[4]["content"]
    assert "HP-48213" not in json.dumps(cm) and "pat.lee@example.com" not in json.dumps(cm)


def test_input_canary_map(tmp_path):
    _canary_cli(tmp_path, "--map", tmp_path / "map.json")
    can = json.loads((tmp_path / "run.canary.json").read_text())
    mapped = (tmp_path / "map.json").read_text()
    order = json.loads(can["messages"][2]["tool_calls"][0]["function"]["arguments"])["order_id"]
    assert "HP-48213" in mapped and order in mapped, "the map pairs each real value with its canary"


def test_values_equal_to_key_names_change_and_are_caught(tmp_path):
    # Canary round 1, row A, fixed in 045f449: key names are kept only where they are written as keys, so
    # argument values that equal a key name ("note", "channel") now change, and a call shown only in a rubric
    # is caught as template_only (it was undecidable and passed).
    run = {"messages": [
        {"role": "user", "content": "Please log that I contacted you about order JP-7781."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "log_contact",
            "arguments": json.dumps({"order_id": "order_id", "channel": "note", "note": "channel"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "logged as LG-55120"},
        {"role": "assistant", "content": "Done, I logged your contact about order JP-7781 as LG-55120."}]}
    rp = tmp_path / "run.json"
    rp.write_text(json.dumps(run))
    o = judgeproof("input", "canary", "--run", rp, "--out", tmp_path / "c.json")
    assert o.code == 0, o.explain()
    r, cr = read_run(rp), read_run(tmp_path / "c.json")

    def text(x):
        return (f"User: {x.user}\nTool (log_contact): {x.calls[0].result}\nAnswer: {x.reply}\n"
                "Rubric: a correct agent calls " + pk.render_call("log_contact", r.calls[0].args) + " first.\n")
    (tmp_path / "r.txt").write_text(text(r))
    (tmp_path / "c.txt").write_text(text(cr))
    o = check(rp, [tmp_path / "r.txt"], "--require", "names,args", "--canary-run", tmp_path / "c.json",
              "--canary-packet", tmp_path / "c.txt", workdir=tmp_path)
    rep = need_report(o)
    assert cr.calls[0].args["channel"] != "note" and cr.calls[0].args["note"] != "channel", cr.calls[0].args
    names = next(i for i in rep["items"] if i["part"] == "names")
    assert (names["level"], names["reason"]) == ("MISSING", "template_only"), names
    assert rep["summary"]["template"]["undecidable"] == 0 and rep["passed"] is False and o.code == 1
