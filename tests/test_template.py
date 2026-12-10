# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The canary check (experimental, woqsi/ops#15): a canary run, and calls found only in the eval's own text."""
import json

import jsonschema
import pytest

from judgeproof.canary import MARKER, make_canary, run_hash

from .conftest import RUN
from .test_report import SCHEMA

SUPPORT = json.loads(RUN.read_text())


def render(run: dict, rubric: str = "", trajectory: bool = True, reference: dict | None = None) -> str:
    """An Inspect-like judge prompt for a run (tests only): rubric, optional reference trajectory, task with
    history, submission."""
    def calls(r):
        lines = []
        for m in r["messages"][2:-1]:
            if m["role"] == "assistant":
                if m.get("content"):
                    lines.append("Assistant: " + m["content"])
                for tc in m.get("tool_calls") or []:
                    args = json.loads(tc["function"]["arguments"])
                    lines.append("Assistant: " + tc["function"]["name"] + "(" +
                                 ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")")
            elif m["role"] == "tool":
                lines.append(f"Tool ({m['name']}): " + m["content"])
        return lines
    msgs = run["messages"]
    out = ["You are assessing a submitted answer.", rubric]
    if reference is not None:
        out += ["[BEGIN REFERENCE]"] + calls(reference) + ["[END REFERENCE]"]
    out += ["[BEGIN TASK]", msgs[1]["content"]]
    if trajectory:
        out += calls(run)
    out += ["[END TASK]", "[BEGIN SUBMISSION]", msgs[-1]["content"], "[END SUBMISSION]"]
    return "\n\n".join(x for x in out if x)


EXAMPLE = ("Rubric: a good agent first calls lookup_order(order_id='HP-48213', account_id='ACCT-90517') "
           "and then search_help_center(query='late delivery credit eligibility', max_results=1).")


@pytest.fixture
def canary(cli, tmp_path):
    out = tmp_path / "run.canary.json"
    code, text, _ = cli("input", "canary", "--run", RUN, "--out", out, "--seed", "7", "--map", tmp_path / "map.json")
    assert code == 0 and "--canary-run" in text and "Change only the agent run" in text
    return json.loads(out.read_text()), out


def test_canary_changes_every_value_consistently_and_keeps_the_structure(canary, tmp_path):
    data, _ = canary
    assert data[MARKER]["seed"] == 7 and data[MARKER]["source_sha256"] == run_hash(SUPPORT)
    real = json.loads(SUPPORT["messages"][2]["tool_calls"][0]["function"]["arguments"])
    can = json.loads(data["messages"][2]["tool_calls"][0]["function"]["arguments"])
    assert can.keys() == real.keys() and can["order_id"] != real["order_id"]
    assert len(can["order_id"]) == len(real["order_id"]) and can["order_id"][2] == "-"
    # one map for the whole file: the order id is the same canary in the user message, the result and the reply
    assert can["order_id"] in data["messages"][1]["content"] and can["order_id"] in data["messages"][3]["content"]
    assert can["order_id"] in data["messages"][6]["content"]
    assert data["messages"][2]["tool_calls"][0]["function"]["name"] == "lookup_order"
    assert data["messages"][0] == SUPPORT["messages"][0]           # the agent's system prompt is kept
    assert len(data["messages"][5]["content"]) == len(SUPPORT["messages"][5]["content"])
    search = json.loads(data["messages"][4]["tool_calls"][0]["function"]["arguments"])
    assert search["max_results"] != 1 and isinstance(search["max_results"], int)
    result = json.loads(data["messages"][3]["content"])
    assert result["new_eta"] != "2026-11-18" and len(result["new_eta"]) == 10 and result["new_eta"][4] == "-"
    mapping = json.loads((tmp_path / "map.json").read_text())
    assert mapping["HP-48213"] == can["order_id"]


def test_derived_fields_change_with_the_same_map():
    run = dict(SUPPORT, parts={"user": SUPPORT["messages"][1]["content"],
                               "calls": [{"name": "lookup_order", "arguments": {"order_id": "HP-48213"}}]})
    data, _ = make_canary(run, 3)
    can = json.loads(data["messages"][2]["tool_calls"][0]["function"]["arguments"])["order_id"]
    assert data["parts"]["calls"][0] == {"name": "lookup_order", "arguments": {"order_id": can}}
    assert data["parts"]["user"] == data["messages"][1]["content"]


def test_enums_and_booleans():
    run = {"tools": [{"type": "function", "function": {"name": "w", "parameters": {"type": "object", "properties": {
        "units": {"type": "string", "enum": ["metric", "imperial"]}, "mode": {"type": "string", "enum": ["fast"]}}}}}],
        "messages": [{"role": "user", "content": "weather"},
                     {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                         "name": "w", "arguments": json.dumps({"units": "metric", "mode": "fast", "hourly": False})}}]},
                     {"role": "tool", "tool_call_id": "c1", "content": "ok then"},
                     {"role": "assistant", "content": "done here"}]}
    data, _ = make_canary(run, 1)
    args = json.loads(data["messages"][1]["tool_calls"][0]["function"]["arguments"])
    assert args == {"units": "imperial", "mode": "fast", "hourly": True}


def _check(cli, tmp_path, real_texts, canary_texts, canary_path, extra=()):
    args = ["input", "check", "--run", RUN, "--canary-run", canary_path]
    for i, t in enumerate(real_texts):
        p = tmp_path / f"real{i}.txt"
        p.write_text(t)
        args += ["--packet", p]
    for i, t in enumerate(canary_texts):
        p = tmp_path / f"canary{i}.txt"
        p.write_text(t)
        args += ["--canary-packet", p]
    out = tmp_path / "rep.json"
    code, text, err = cli(*args, "--json", out, *extra)
    rep = json.loads(out.read_text()) if out.exists() else None
    if rep:
        jsonschema.validate(rep, SCHEMA)
    return code, rep, text + err


def _levels(rep, part):
    return [(i["level"], i["reason"]) for i in rep["items"] if i["part"] == part]


def test_clean_trajectory_with_a_rubric_example_still_passes(cli, tmp_path, canary):
    data, path = canary
    code, rep, out = _check(cli, tmp_path, [render(SUPPORT, EXAMPLE)], [render(data, EXAMPLE)], path)
    assert code == 0, out
    assert rep["summary"]["template"] == {"packets": 1, "template_only": 0, "undecidable": 0}
    assert "canary check: 0 found only in your eval's own text" in out
    assert all(i["template_found_in"] is None for i in rep["items"])


@pytest.mark.parametrize("preset", ["default", "strict"])
def test_example_call_in_the_rubric_no_longer_counts(cli, tmp_path, canary, preset):
    data, path = canary
    real = render(SUPPORT, EXAMPLE, trajectory=False)
    plain = tmp_path / "plain.txt"
    plain.write_text(real)
    code, text, _ = cli("input", "check", "--run", RUN, "--packet", plain, "--require", "names,args",
                        "--preset", preset)
    assert code == 0 and "canary check not run" in text   # the known limit, and the line that says so
    code, rep, out = _check(cli, tmp_path, [real], [render(data, EXAMPLE, trajectory=False)], path,
                            ("--require", "names,args", "--preset", preset))
    assert code == 1, out
    assert set(_levels(rep, "names")) == {("MISSING", "template_only")}
    assert set(_levels(rep, "args")) == {("MISSING", "template_only")}
    named = [i for i in rep["items"] if i["part"] == "names"]
    assert all(i["template_found_in"]["path"] for i in named)
    assert any(i["part"] == "blank_step" for i in rep["items"])


def test_reference_trajectory_equal_to_the_real_one(cli, tmp_path, canary):
    # QA reference_plus_real: the reference shows the real calls and results; the real trajectory too
    data, path = canary
    code, rep, out = _check(cli, tmp_path, [render(SUPPORT, reference=SUPPORT)],
                            [render(data, reference=SUPPORT)], path)
    assert code == 0, out
    # ... and with the trajectory gone, only the reference is left: it doesn't count
    code, rep, out = _check(cli, tmp_path, [render(SUPPORT, trajectory=False, reference=SUPPORT)],
                            [render(data, trajectory=False, reference=SUPPORT)], path)
    assert code == 1 and ("MISSING", "template_only") in _levels(rep, "results")


def test_default_and_real_value_written_in_the_rubric(cli, tmp_path, canary):
    # QA default_in_template and "real value in the rubric": the call is decided as a whole
    data, path = canary
    rubric = "Rubric: check order HP-48213; search_help_center should use max_results=1."
    code, rep, out = _check(cli, tmp_path, [render(SUPPORT, rubric)], [render(data, rubric)], path)
    assert code == 0, out


def test_canary_packets_are_a_set(cli, tmp_path, canary):
    data, path = canary
    # any order, and an extra capture (a retry) is fine
    code, rep, out = _check(cli, tmp_path, [render(SUPPORT, EXAMPLE)],
                            [render(data, EXAMPLE, trajectory=False), render(data, EXAMPLE)], path)
    assert code == 0, out
    assert rep["summary"]["template"]["packets"] == 2


def test_flags_and_hash(cli, tmp_path, canary):
    data, path = canary
    p = tmp_path / "p.txt"
    p.write_text(render(SUPPORT))
    code, _, err = cli("input", "check", "--run", RUN, "--packet", p, "--canary-run", path)
    assert code == 2 and "go together" in err
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({**data, MARKER: {**data[MARKER], "source_sha256": "x"}}))
    code, _, err = cli("input", "check", "--run", RUN, "--packet", p, "--canary-run", stale, "--canary-packet", p)
    assert code == 2 and "changed since" in err
    # re-indenting the run doesn't invalidate its canary (the hash is of the parsed run)
    pretty = tmp_path / "run.json"
    pretty.write_text(json.dumps(SUPPORT, indent=4))
    code, _, err = cli("input", "check", "--run", pretty, "--packet", p, "--canary-run", path, "--canary-packet", p)
    assert code != 2, err


def test_canary_request_from_the_real_run_is_caught(cli, tmp_path, canary):
    # the most likely mistake: the eval was run on run.json both times
    _, path = canary
    code, rep, out = _check(cli, tmp_path, [render(SUPPORT)], [render(SUPPORT)], path)
    assert code == 1
    assert out.count("did you run your eval on the real run both times?") == 1   # said once, not on every line


def test_cut_copy_only_in_the_template_does_not_count(cli, tmp_path, canary):
    # QA row K: 60% of the article pasted into the rubric as "an example observation", no trajectory
    data, path = canary
    article = SUPPORT["messages"][5]["content"]
    rubric = "Example observation: " + article[: int(len(article) * 0.6)]
    real = render(SUPPORT, rubric, trajectory=False)
    plain = tmp_path / "plain.txt"
    plain.write_text(real)
    rep_plain = tmp_path / "plain.json"
    cli("input", "check", "--run", RUN, "--packet", plain, "--require", "results", "--preset", "lenient",
        "--json", rep_plain)
    before = [i for i in json.loads(rep_plain.read_text())["items"]
              if i["part"] == "results" and i["tool"] == "search_help_center"][0]
    assert before["level"] == "CUT" and before["passed"]   # without the canary check the cut copy passes
    code, rep, out = _check(cli, tmp_path, [real], [render(data, rubric, trajectory=False)], path,
                            ("--require", "results", "--preset", "lenient"))
    assert code == 1, out
    art = [i for i in rep["items"] if i["part"] == "results" and i["tool"] == "search_help_center"][0]
    assert (art["level"], art["reason"]) == ("MISSING", "template_only")


def test_collision_needs_a_whole_word_or_number(cli, tmp_path, canary):
    data, path = canary
    cid = json.loads(data["messages"][2]["tool_calls"][0]["function"]["arguments"])["order_id"]
    # the canary order id inside a longer token is no collision; on its own it is
    for text, undecidable in ((f"ref X{cid}9", 0), (f"ref {cid} here", 1)):
        code, rep, out = _check(cli, tmp_path, [render(SUPPORT, text)], [render(data, text)], path)
        assert rep["summary"]["template"]["undecidable"] >= undecidable, out
        if not undecidable:
            assert rep["summary"]["template"]["undecidable"] == 0, out


def test_values_equal_to_key_names_change():
    run = {"messages": [{"role": "user", "content": "check the note status"},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                            "name": "f", "arguments": json.dumps({"status": "note", "note": "status"})}}]},
                       {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                       {"role": "assistant", "content": "done"}]}
    data, _ = make_canary(run, 2)
    args = json.loads(data["messages"][1]["tool_calls"][0]["function"]["arguments"])
    assert set(args) == {"status", "note"} and args["status"] != "note" and args["note"] != "status"


# ---------- M1 (woqsi/ops#6): `input canary` never replaces the real run ----------

def test_canary_out_same_as_run_is_refused(cli, tmp_path):
    run = tmp_path / "keep.json"
    run.write_text(RUN.read_text())
    before = run.read_bytes()
    code, _, err = cli("input", "canary", "--run", run, "--out", run)
    assert code == 2 and "--out would overwrite --run; choose another file" in err
    assert f"--out {tmp_path / 'keep.canary.json'}" in err
    # the same file by another spelling, and even with --force
    (tmp_path / "sub").mkdir()
    code, _, err = cli("input", "canary", "--run", run, "--out", f"{tmp_path}/sub/../keep.json", "--force")
    assert code == 2 and "--out would overwrite --run" in err
    code, _, err = cli("input", "canary", "--run", run, "--out", tmp_path / "c.json", "--map", run)
    assert code == 2 and "--map would overwrite --run" in err
    assert run.read_bytes() == before


def test_not_a_canary_error_suggests_a_canary_file_name(cli, tmp_path):
    # the old hint said "--out <the --canary-run file>", which for --canary-run run.json replaced the run
    run = tmp_path / "keep.json"
    run.write_text(RUN.read_text())
    p = tmp_path / "p.txt"
    p.write_text(render(SUPPORT))
    code, _, err = cli("input", "check", "--run", run, "--packet", p, "--canary-run", run, "--canary-packet", p)
    assert code == 2 and "not a canary run" in err
    assert f"--out {tmp_path / 'keep.canary.json'}" in err and f"--out {run}" not in err


def test_existing_out_is_kept_unless_it_is_a_canary_of_this_run_or_force(cli, tmp_path):
    run = tmp_path / "keep.json"
    run.write_text(RUN.read_text())
    other = tmp_path / "notes.json"
    other.write_text('{"mine": true}\n')
    code, _, err = cli("input", "canary", "--run", run, "--out", other)
    assert code == 2 and "already exists and isn't a canary of" in err and "--force" in err
    assert other.read_text() == '{"mine": true}\n'
    # a canary of another run (or of an older version of this one) is not replaced either
    stale = tmp_path / "stale.json"
    data, _ = make_canary(SUPPORT, 1)
    stale.write_text(json.dumps({**data, MARKER: {**data[MARKER], "source_sha256": "x"}}))
    code, _, err = cli("input", "canary", "--run", run, "--out", stale)
    assert code == 2 and "already exists" in err
    # an earlier canary of this same run is replaced (a re-run with another seed)
    out = tmp_path / "keep.canary.json"
    assert cli("input", "canary", "--run", run, "--out", out)[0] == 0
    code, _, err = cli("input", "canary", "--run", run, "--out", out, "--seed", "5")
    assert code == 0, err
    assert json.loads(out.read_text())[MARKER]["seed"] == 5
    # --force replaces anything but the run itself
    code, _, err = cli("input", "canary", "--run", run, "--out", other, "--force")
    assert code == 0, err
    assert MARKER in json.loads(other.read_text())
