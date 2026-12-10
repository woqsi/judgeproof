# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Property-based tests (plan 4.4), with hypothesis.

Round trip: a random agent run, written by a small writer for each shape (JSON
pasted in text, call syntax + labelled blocks, ReAct labels, native OpenAI,
native Anthropic), must read back with every call, argument and result
VERIFIED. Detection: one random change from the attack table must always make
the check fail.
"""
import itertools
import json
import tempfile

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from .attack.generator import PROSE, bump
from .qa import packets as pk
from .qa.cli import check, need_report
from .qa.keys import Expect, compare
from .qa.render import NATIVE_WRITERS, WRITERS
from .qa.runs import read_run

TOOLS = ["lookup_order", "get_weather", "search_docs", "create_ticket", "fetch_invoice", "send_receipt"]
KEYS = ["order_id", "city", "query", "limit", "include_archived", "ratio", "account", "region"]
FIELDS = ["status", "total", "eta", "carrier", "count", "score", "paid", "note"]
WORDS = ["please", "check", "my", "account", "today", "thanks", "help", "with", "this", "issue", "quickly", "kindly"]
_uid = itertools.count(1000)

SETTINGS = settings(max_examples=25, deadline=None, derandomize=True, database=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


@st.composite
def scalar(draw):
    """Values that can't be confused with each other or with the prose around them."""
    n = next(_uid)
    kind = draw(st.sampled_from(["str", "int", "float", "bool"]))
    if kind == "str":
        stem = draw(st.text(alphabet="ABCDEFGHJKLMNPQRSTUVWXYZ", min_size=2, max_size=4))
        return f"{stem}-{n}{draw(st.sampled_from(['', 'x', ' east', ' ✓', ' 東']))}"
    if kind == "int":
        return n * 7 + draw(st.integers(0, 6))
    if kind == "float":
        return n + draw(st.sampled_from([0.25, 0.5, 0.75, 0.125]))
    return draw(st.booleans())


@st.composite
def call_spec(draw):
    name = draw(st.sampled_from(TOOLS))
    keys = draw(st.lists(st.sampled_from(KEYS), min_size=1, max_size=3, unique=True))
    args = {k: draw(scalar()) for k in keys}
    if draw(st.booleans()):
        fields = draw(st.lists(st.sampled_from(FIELDS), min_size=1, max_size=4, unique=True))
        result = json.dumps({f: draw(scalar()) for f in fields}, ensure_ascii=False)
    else:
        result = f"Result {next(_uid)}: " + " ".join(draw(st.lists(st.sampled_from(WORDS), min_size=3, max_size=8)))
    return name, args, result


@st.composite
def run_spec(draw):
    steps = draw(st.lists(st.lists(call_spec(), min_size=1, max_size=2), min_size=1, max_size=3))
    user = "Hi, " + " ".join(draw(st.lists(st.sampled_from(WORDS), min_size=3, max_size=8))) + "?"
    reply = "Done: " + " ".join(draw(st.lists(st.sampled_from(WORDS), min_size=3, max_size=8))) + "."
    fmt = draw(st.sampled_from(["openai", "anthropic"]))
    return {"user": user, "reply": reply, "steps": steps, "format": fmt}


def build_run(spec) -> dict:
    n = itertools.count(1)
    if spec["format"] == "openai":
        msgs = [{"role": "system", "content": "You are a helpful agent."}, {"role": "user", "content": spec["user"]}]
        for step in spec["steps"]:
            ids = [f"call_{next(n)}" for _ in step]
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": i, "type": "function", "function": {"name": c[0], "arguments": json.dumps(c[1], ensure_ascii=False)}}
                for i, c in zip(ids, step)]})
            msgs += [{"role": "tool", "tool_call_id": i, "name": c[0], "content": c[2]} for i, c in zip(ids, step)]
        msgs.append({"role": "assistant", "content": spec["reply"]})
        return {"messages": msgs}
    msgs = [{"role": "user", "content": spec["user"]}]
    for step in spec["steps"]:
        ids = [f"toolu_{next(n)}" for _ in step]
        msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": c[0], "input": c[1]}
                                                      for i, c in zip(ids, step)]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": c[2]}
                                                 for i, c in zip(ids, step)]})
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": spec["reply"]}]})
    return {"system": "You are a helpful agent.", "messages": msgs}


def _expected(run, shape):
    text_level = "VERIFIED" if shape in NATIVE_WRITERS else "FOUND_IN_TEXT"
    ex = [Expect("user", level=text_level, accept=("VERIFIED",)), Expect("reply", level=text_level, accept=("VERIFIED",))]
    seen: dict = {}
    for c in run.calls:
        o = seen.get(c.name, 0)
        seen[c.name] = o + 1
        ex.append(Expect("names", c.name, None, o, "VERIFIED"))
        ex.append(Expect("results", c.name, None, o, "VERIFIED"))
        for k in c.args:
            ka = sum(1 for x in run.calls[:c.index] if x.name == c.name and k in x.args)
            ex.append(Expect("args", c.name, k, ka, "VERIFIED"))
    return ex


def _write(d, spec, shape):
    run_path = d / "run.json"
    run_path.write_text(json.dumps(build_run(spec), ensure_ascii=False), encoding="utf-8")
    run = read_run(run_path)
    packet = WRITERS[shape](run)
    return run_path, run, packet


@SETTINGS
@given(spec=run_spec(), shape=st.sampled_from(sorted(WRITERS)))
def test_round_trip_reads_back_verified(spec, shape):
    with tempfile.TemporaryDirectory() as td:
        import pathlib
        d = pathlib.Path(td)
        run_path, run, packet = _write(d, spec, shape)
        o = check(run_path, [packet.write(d / "p")], workdir=d)
        rep = need_report(o)
        probs = compare(_expected(run, shape), rep)
        assert not probs, f"{shape}:\n  " + "\n  ".join(probs) + "\n\n" + packet.dumps()[:3000]
        assert rep["passed"] is True and o.code == 0


ATTACKS = ["remove_call", "remove_result", "change_arg", "change_field", "prose"]


@SETTINGS
@given(spec=run_spec(), shape=st.sampled_from(sorted(WRITERS)), attack=st.sampled_from(ATTACKS), data=st.data())
def test_a_single_attack_is_always_detected(spec, shape, attack, data):
    import pathlib
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        run_path, run, packet = _write(d, spec, shape)
        call = data.draw(st.sampled_from(run.calls), label="call")
        if attack == "remove_call":
            bad = pk.remove_call(packet, run, call)
        elif attack == "remove_result":
            bad = pk.remove_result(packet, run, call)
        elif attack == "change_arg":
            k = data.draw(st.sampled_from(sorted(call.args)), label="arg")
            bad = pk.set_args(packet, run, call, {**call.args, k: bump(call.args[k])})
        elif attack == "change_field" and isinstance(call.result_json, dict):
            f = data.draw(st.sampled_from(sorted(call.result_json)), label="field")
            new = {**call.result_json, f: bump(call.result_json[f])}
            bad = pk.set_result(packet, run, call, json.dumps(new, ensure_ascii=False), new)
        elif attack == "change_field":  # text result: change one word
            bad = pk.set_result(packet, run, call, call.result.replace("Result", "Resolt", 1))
        else:
            phrase = data.draw(st.sampled_from(PROSE), label="phrase").format(name=call.name)
            bad = pk.replace_call_with_text(packet, run, call, phrase)
        assert bad.dumps() != packet.dumps(), "test bug: the attack changed nothing"
        o = check(run_path, [bad.write(d / "bad")], workdir=d)
        rep = need_report(o)
        assert rep["passed"] is False and o.code == 1, (
            f"{attack} on {call.name} in a {shape} request was not detected\n" + bad.dumps()[:3000])
