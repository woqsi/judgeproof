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
    assert "[FAIL] tool name 'lookup_order' (step 2): missing: 'lookup_order'" in out
    assert "missing: 'ACCT-90517'" in out
    assert "[FAIL] blank step: step 2" in out
    assert "BLOCK: 7 check(s) failed" in out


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
    assert "of it" in out
    code, _, _ = cli("input", "check", "--run", RUN, "--packet", cut, "--min-result-coverage", "0.3")
    assert code == 0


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
