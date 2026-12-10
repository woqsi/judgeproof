# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Value comparison and the run readers (0.2.0)."""
import json

import pytest

from judgeproof.events import Compare
from judgeproof.readers import detect_format, read_run

from .conftest import RUN


@pytest.mark.parametrize("a,b", [
    (45, "45"), (45, 45.0), ("45", " 45 "), (True, "true"), (False, "False"), (None, "null"),
    ("Late  delivery\ncredit", "Late delivery credit"), ("café", "café"),
    ({"a": 1, "b": [1, 2]}, {"b": ["1", 2], "a": "1"}),
])
def test_values_that_match(a, b):
    assert Compare().diff(a, b) == []


@pytest.mark.parametrize("a,b", [
    ("00123", 123), ("0123", "123"), ("+45", 45), ("1e3", 1000), (12345678901234567, 12345678901234568),
    (45, "450"), ("HP-48213", "HP-48218"), (True, "yes"), ("Abc", "abc"), ([1, 2], [1]), ({"a": 1}, "a=1"),
])
def test_values_that_differ(a, b):
    assert Compare().diff(a, b) != []


def test_compare_settings():
    assert Compare(number_tolerance=0.01).diff(19.99, 20.0) == []
    assert Compare().diff(19.99, 20.0) != []
    assert Compare(case_sensitive=False).diff("Delayed", "DELAYED") == []
    assert Compare(redaction_markers=("[REDACTED]",)).diff("1Z999", "[REDACTED]") == [
        ("", "redacted", "1Z999", "[REDACTED]")]
    assert Compare(redaction_markers=("[REDACTED]",)).diff({"a": "x"}, "[REDACTED]")[0][1] == "changed"  # leaves only
    assert Compare(ignore_fields=("timestamp",)).diff({"a": 1, "meta": {"timestamp": 5}},
                                                      {"a": 1, "meta": {"timestamp": 9}}) == []


def test_diff_names_the_field():
    diffs = Compare().diff({"order": {"status": "delayed", "eta": "x"}}, {"order": {"status": "held"}})
    assert ("order.status", "changed", "delayed", "held") in diffs
    assert ("order.eta", "missing", "x", None) in diffs


def test_openai_reader_on_the_support_run():
    run = read_run(json.loads(RUN.read_text()))
    assert run.format == "openai_chat"
    assert [(c.name, c.step) for c in run.calls] == [("lookup_order", 2), ("search_help_center", 4)]
    assert run.calls[0].args == {"order_id": "HP-48213", "account_id": "ACCT-90517"}
    assert [r.step for r in run.results] == [3, 5]
    assert run.results[0].call is run.calls[0] and run.results[0].value["status"] == "delayed"
    assert run.results[1].value is None   # plain text
    assert [u.step for u in run.users] == [1] and run.reply.step == 6
    assert run.call_only_steps == [(2, [0])]


def to_anthropic(openai_run: dict) -> dict:
    """The support run in Anthropic Messages format (tests only)."""
    out, system = [], None
    for m in openai_run["messages"]:
        if m["role"] == "system":
            system = m["content"]
        elif m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                               "input": json.loads(tc["function"]["arguments"])})
            out.append({"role": "assistant", "content": blocks})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": m["tool_call_id"],
                                                     "content": [{"type": "text", "text": m["content"]}]}]})
    return {"system": system, "messages": out}


def test_anthropic_reader():
    data = to_anthropic(json.loads(RUN.read_text()))
    assert detect_format(data) == "anthropic_messages"
    assert detect_format(data["messages"]) == "anthropic_messages"   # a bare list of messages
    run = read_run(data)
    assert run.format == "anthropic_messages"
    assert [(c.name, c.call_id) for c in run.calls] == [("lookup_order", "call_1"), ("search_help_center", "call_2")]
    assert run.results[0].call is run.calls[0] and run.results[0].value["new_eta"] == "2026-11-18"
    assert [u.text[:2] for u in run.users] == ["Hi"]   # tool_result-only user turns are not user messages
    assert run.reply.text.startswith("Sorry about the wait")
    assert run.call_only_steps == [(1, [0])]


def test_anthropic_run_checks_like_the_openai_one(cli, tmp_path):
    from .conftest import packets
    path = tmp_path / "anthropic_run.json"
    path.write_text(json.dumps(to_anthropic(json.loads(RUN.read_text()))))
    code, out, _ = cli("input", "check", "--run", path, "--packet", packets("inspect-history")[0])
    assert code == 0, out
    assert "anthropic_messages run" in out
    # forced to the wrong reader, it would read no calls and pass vacuously: exit 2 instead
    code, _, err = cli("input", "check", "--run", path, "--packet", packets("inspect-history")[0],
                       "--run-format", "openai_chat")
    assert code == 2 and "looks like anthropic_messages" in err
    code, out, _ = cli("input", "check", "--run", path, "--packet", packets("inspect-default")[0])
    assert code == 1 and "[FAIL] blank step (step 1)" in out


def test_bad_runs():
    with pytest.raises(ValueError, match="expected a list of chat messages"):
        read_run({"not": "messages"})
    with pytest.raises(ValueError):
        read_run([1, 2])


def test_number_rules():
    c = Compare(number_tolerance=1)
    assert c.diff(48213, 48214) == []            # tolerance applies to JSON numbers
    assert c.diff("48213", "48214") != []        # but two strings compare as strings
    assert c.diff("48213", 48214) != []          # and a numeral string is compared exactly
    assert Compare().diff("45.0", 45) == [] and Compare().diff(0.1 + 0.2, 0.3) == []


def test_cut_strings():
    c = Compare()
    assert c.diff("Article one two three", "Article one [truncated]")[0][1] == "cut"   # a marker: a cut
    assert c.diff("Article one two three", "Article one")[0][1] == "changed"   # short, no marker: a change
    assert c.diff("1Z999AA10123456784", "1Z999AA1012345678")[0][1] == "changed"
    long = "word " * 80
    assert c.diff(long, long[:200])[0][1] == "cut"          # long and a real part hidden: a cut
    assert c.diff(long, long[:-10])[0][1] == "changed"      # only a few characters hidden: a change
    assert c.diff("Article one two three", "Article two")[0][1] == "changed"


def test_run_with_tool_blocks_but_no_calls_is_an_error():
    with pytest.raises(ValueError, match="no tool calls"):
        read_run([{"role": "tool", "tool_call_id": "x", "content": "ok"}])
    assert read_run([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]).calls == []
