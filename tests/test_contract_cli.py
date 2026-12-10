# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Flags kept from 0.1.x still work next to the new ones (plan 0.2.0 item 9):
--require, --min-result-coverage, --spec, --manifest, `input verify`, the
run formats --run accepts (contract v2), and exit codes 0/1/2."""
import json

from .qa import packets as pk
from .qa.cli import check, judgeproof, need_report
from .qa.keys import all_cases
from .qa.runs import read_run

CASES = {c.id: c for c in all_cases()}


def _case(cid):
    c = CASES[cid]
    return c.run, c.packets


def test_require_flag_limits_the_parts_checked(tmp_path):
    run, packets = _case("captures/phoenix-tool-selection")
    o = check(run, packets, workdir=tmp_path)
    assert need_report(o)["passed"] is False and o.code == 1
    o = check(run, packets, "--require", "user,names,args", workdir=tmp_path)
    rep = need_report(o)
    assert rep["passed"] is True and o.code == 0
    assert sorted(rep["settings"]["require"]) == ["args", "names", "user"]


def test_min_result_coverage_flag_alone_as_in_0_1(tmp_path):
    # v2 decision 1: the flag alone lets a CUT result pass, as in 0.1.x
    run, packets = _case("runs/long-retrieval/judges/react-truncated")  # 6.6% of the result reached the judge
    o = check(run, packets, "--min-result-coverage", "0.05", workdir=tmp_path)
    rep = need_report(o)
    assert rep["passed"] is True and o.code == 0 and rep["settings"]["min_result_coverage"] == 0.05
    assert "CUT" in rep["settings"]["pass_levels"], "v3 decision 1: the report shows why it passed"
    o = check(run, packets, "--min-result-coverage", "0.1", workdir=tmp_path)
    assert need_report(o)["passed"] is False and o.code == 1


def test_0_1_command_still_gives_the_same_verdict(tmp_path):
    # PRODUCT 2.2 #1: `--require user,names,args --min-result-coverage 0.5` on a half-present result
    c = CASES["captures/inspect-history"]
    run = read_run(c.run)
    art = run.calls[1]
    p = pk.set_result(pk.Packet.load(c.packets[0]), run, art, art.result[: int(len(art.result) * 0.6)]).write(tmp_path / "p")
    o = check(c.run, [p], "--min-result-coverage", "0.5", workdir=tmp_path)
    assert o.code == 0 and need_report(o)["passed"] is True
    o = check(c.run, [p], "--require", "user,names,args", "--min-result-coverage", "0.5", workdir=tmp_path)
    assert o.code == 0 and need_report(o)["passed"] is True
    o = check(c.run, [p], workdir=tmp_path)
    assert o.code == 1


def _spec(tmp_path, checks):
    spec = {"criteria": [{"id": "status-and-date-match-order-lookup", "needs": ["results", "reply"]},
                         {"id": "answers-the-customer", "needs": ["user", "reply"]}], "checks": checks}
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    return p


def test_spec_fails_when_a_criterion_is_not_covered(tmp_path):
    run, packets = _case("captures/inspect-history")
    o = check(run, packets, "--spec", _spec(tmp_path, ["user", "names", "args", "reply"]), workdir=tmp_path)
    rep = need_report(o)
    assert o.code == 1 and rep["passed"] is False
    assert all(i["passed"] for i in rep["items"]), "the items pass; only the spec check fails"


def test_spec_passes_when_every_criterion_is_covered(tmp_path):
    run, packets = _case("captures/inspect-history")
    o = check(run, packets, "--spec", _spec(tmp_path, ["user", "names", "args", "results", "reply"]), workdir=tmp_path)
    assert o.code == 0 and need_report(o)["passed"] is True


def test_manifest_then_verify(tmp_path):
    run, packets = _case("captures/deepeval-trace")
    manifest = tmp_path / "m.json"
    o = check(run, packets, "--manifest", manifest, workdir=tmp_path)
    assert o.code == 0 and need_report(o)["passed"] is True
    m = json.loads(manifest.read_text())
    assert m["passed"] is True and len(m["packets"]) == 2 and m["tool"] == "judgeproof input check"
    assert judgeproof("input", "verify", "--manifest", manifest, "--packet", packets[0]).code == 0
    changed = tmp_path / "changed.json"
    changed.write_bytes(packets[0].read_bytes() + b" ")
    assert judgeproof("input", "verify", "--manifest", manifest, "--packet", changed).code == 1


def test_verify_refuses_a_failed_manifest(tmp_path):
    run, packets = _case("captures/inspect-default")
    manifest = tmp_path / "m.json"
    assert check(run, packets, "--manifest", manifest, workdir=tmp_path).code == 1
    assert judgeproof("input", "verify", "--manifest", manifest, "--packet", packets[0]).code == 1


def test_plain_text_packet_still_works(tmp_path):
    c = CASES["captures/inspect-history"]
    txt = sorted(c.packets[0].parent.glob("*.prompt.txt"))[0]
    o = check(c.run, [txt], workdir=tmp_path)
    rep = need_report(o)
    assert o.code == 0 and rep["passed"] is True


def test_run_as_a_bare_list_of_messages(tmp_path):
    c = CASES["captures/inspect-history"]
    msgs = json.loads(c.run.read_text())["messages"]
    bare = tmp_path / "run.json"
    bare.write_text(json.dumps(msgs))
    o = check(bare, c.packets, workdir=tmp_path)
    assert o.code == 0 and need_report(o)["passed"] is True


def test_anthropic_run_is_detected(tmp_path):
    c = CASES["runs/anthropic-multilingual/judges/native-anthropic"]
    o = check(c.run, c.packets, workdir=tmp_path)
    rep = need_report(o)
    assert o.code == 0 and rep["passed"] is True
    assert {i["tool"] for i in rep["items"] if i["part"] == "names"} == {"lookup_order", "log_contact"}


def test_anthropic_run_with_system_as_blocks(tmp_path):
    c = CASES["runs/anthropic-multilingual/judges/native-anthropic"]
    run = json.loads(c.run.read_text())
    run["system"] = [{"type": "text", "text": run["system"]}]
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run, ensure_ascii=False))
    o = check(p, c.packets, workdir=tmp_path)
    assert o.code == 0 and need_report(o)["passed"] is True


def test_anthropic_run_as_a_bare_list(tmp_path):
    # v2 decision 3: auto-detect takes a bare list of Anthropic messages
    c = CASES["runs/anthropic-multilingual/judges/native-anthropic"]
    p = tmp_path / "run.json"
    p.write_text(json.dumps(json.loads(c.run.read_text())["messages"], ensure_ascii=False))
    o = check(p, c.packets, workdir=tmp_path)
    rep = need_report(o)
    assert o.code == 0 and rep["passed"] is True and rep["run"]["format"] == "anthropic_messages"


def test_unrecognised_run_format_exits_2(tmp_path):
    run, packets = _case("captures/inspect-history")
    bad = tmp_path / "run.json"
    bad.write_text(json.dumps({"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}))
    o = judgeproof("input", "check", "--run", bad, "--packet", packets[0])
    assert o.code == 2 and not o.crash, o.explain()


def test_exit_codes(tmp_path):
    run, packets = _case("captures/inspect-history")
    assert check(run, packets, workdir=tmp_path).code == 0
    run2, packets2 = _case("captures/inspect-default")
    assert check(run2, packets2, workdir=tmp_path).code == 1
    o = judgeproof("input", "check", "--run", tmp_path / "missing.json", "--packet", packets[0])
    assert o.code == 2 and not o.crash, o.explain()
