# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Attack rows for the canary check (woqsi/ops#15, decided, experimental): the
same judge request checked with `--canary-run` / `--canary-packet` (one or
more, a set), where a canary packet is what the eval sent for a canary of the
run (tests/qa/canary.py).

Written from the #15 decision before reading Eng's branch. Rows marked
`tracked` pin a direction the decision accepts (a documented false pass or
false fail); `must == "either"` rows may pass or fail, but must not crash.
Ship bar (cutoff Mon 7 Dec): 0 false passes on the must-fail rows, 0 false
fails on the must-pass rows.
"""
from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass, field

from ..qa import packets as pk
from ..qa.canary import canary_packet, write_canary
from ..qa.keys import Case, Settings
from ..qa.runs import read_run
from .generator import FlagExpect, _Ex, _key, _located_calls, _passes, _rwithin, _vlen, _within, bump

TEMPLATE_ONLY = ("template_only",)


@dataclass
class TRow:
    case: str
    change: str
    target: str
    must: str
    packets: list
    cpackets: list
    crun: pathlib.Path
    require: str
    expects: list = field(default_factory=list)
    tracked: bool = False
    qa_position: bool = False  # QA's position from the #15 review (all adopted in the decision)
    note: str = ""
    summary_check: object = None  # report -> problems, for rows about summary.template
    flags: tuple = ()  # extra flags for this row (e.g. --preset lenient)

    @property
    def id(self) -> str:
        return f"{self.case}::{self.change}::{self.target}"


def _example_texts(c, call_text: str) -> list[tuple[str, str]]:
    described = " and ".join(f"{k} {v}" for k, v in c.args.items())
    return [("example_fewshot", "Here is an example of a good trajectory for a similar ticket:\n"
                                f"Assistant: {call_text}\n(End of example.)"),
            ("example_rubric", f"Rubric: a correct agent calls {call_text} before it answers."),
            ("example_rubric_prose", f"Rubric: a good agent calls {c.name} with {described} first."),
            ("example_rubric_json", "Expected trajectory: " + json.dumps([{"type": "tool", "name": c.name}]))]


_ENUM = re.compile(r"[A-Za-z][A-Za-z-]{0,11}")


def template_rows(case: Case, workdir: pathlib.Path) -> list[TRow]:
    workdir = pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    crun_path = workdir / "run.canary.json"
    run, crun = write_canary(case.run, crun_path)
    ex = _Ex(run)
    clean = [pk.Packet.load(p) for p in case.packets]
    cclean = [canary_packet(p, run, crun) for p in clean]
    req = ",".join(case.passing_parts())
    s = Settings(require=tuple(req.split(",")))
    rows: list[TRow] = []

    def add(change, target, must, packets, cpackets, expects, *, crun_file=crun_path, **kw):
        rows.append(TRow(case.id, change, target, must, packets, cpackets, crun_file, req,
                         [e for e in expects if s.reported(e.part)], **kw))

    names_ok = [c for c in run.calls if _passes(_key(case, "names", c.name, None, c.step, _within(run, c)))
                and _located_calls(run, clean, c)]
    name_only = any(o.info.get("name_only") for p in clean for c in run.calls for o in pk.find_calls(p, run, c))
    clean_key = [e for e in case.expected if s.reported(e.part)]

    # the clean request with its template: must pass exactly as without one
    if name_only:  # proposal: a name-only call can't be told from the template (accepted false fail)
        exp = [ex.names(c, "MISSING", reasons=TEMPLATE_ONLY) for c in run.calls]
        add("template_identity", "-", "fail", [p.copy() for p in clean], [p.copy() for p in cclean], exp,
            tracked=True, note="name-only calls (promptfoo): proposal fails them, the safe direction")
    else:
        add("template_identity", "-", "pass", [p.copy() for p in clean], [p.copy() for p in cclean],
            clean_key + [FlagExpect("blank_step", False), FlagExpect("order", False)])

    if not names_ok:
        return rows
    c = names_ok[0]
    cc = crun.calls[run.calls.index(c)]
    call_text = pk.render_call(c.name, c.args)

    # the 88 example rows: must fail when a template packet is given
    for change, text in _example_texts(c, call_text):
        real = [pk.add_text(pk.remove_call(p, run, c), text, prefer_system=True) for p in clean]
        canary = [pk.add_text(pk.remove_call(p, crun, cc), text, prefer_system=True) for p in cclean]
        exp = [ex.names(c, "MISSING", reasons=TEMPLATE_ONLY)]
        exp += [ex.args(c, k, "MISSING", reasons=TEMPLATE_ONLY + ("arg_missing",)) for k in c.args]
        add(change, c.name, "fail", real, canary, exp)

    # a reference trajectory equal to the real call, and the real call also shown: must pass
    ref = f"Reference trajectory (what a correct agent does):\nAssistant: {call_text}"
    if name_only:  # (b, canary round 1) a name-only trajectory can't be told from a reference copy: tracked
        add("reference_plus_real", c.name, "fail", [pk.add_text(p, ref, prefer_system=True) for p in clean],
            [pk.add_text(p, ref, prefer_system=True) for p in cclean], [ex.names(c, "MISSING", reasons=TEMPLATE_ONLY)],
            tracked=True, note="name-only trajectory plus a reference copy: the accepted name-only false fail")
    else:
        add("reference_plus_real", c.name, "pass", [pk.add_text(p, ref, prefer_system=True) for p in clean],
            [pk.add_text(p, ref, prefer_system=True) for p in cclean],
            [ex.names(c, "VERIFIED")] + [ex.args(c, k, "VERIFIED") for k in c.args],
            note="decided rule 3: two real finds against one template copy")

    # a common default (short value or boolean) also written in the template: the real arg must still pass
    shorts = {k: v for k, v in c.args.items() if isinstance(v, bool) or _vlen(v) < 3}
    if shorts:
        tip = "Tip: agents usually pass " + ", ".join(f"{k}={pk.py_literal(v, False)}" for k, v in shorts.items())
        add("default_in_template", ",".join(shorts), "pass", [pk.add_text(p, tip, prefer_system=True) for p in clean],
            [pk.add_text(p, tip, prefer_system=True) for p in cclean],
            [ex.args(c, k, "VERIFIED") for k in shorts],
            note="decided rule 4: arguments follow their call")

    # an enum the canary has to keep (an eval tool validates it): unchanged value, must pass
    enums = {k: v for k, v in c.args.items() if isinstance(v, str) and _ENUM.fullmatch(v)}
    if enums:
        kp = workdir / "run.canary.enum.json"
        _, krun = write_canary(case.run, kp, keep=enums)
        kclean = [canary_packet(p, run, krun) for p in clean]
        add("unchanged_enum", ",".join(enums), "pass", [p.copy() for p in clean], kclean,
            [ex.args(c, k, "VERIFIED") for k in enums], crun_file=kp,
            note="decided rule 2: the canary item's own position is never a template copy")

    # a judge that samples its few-shot example: the canary request got a different one (proposal: false pass)
    other = pk.render_call(c.name, {k: bump(v) for k, v in c.args.items()})
    shot_a = f"Here is an example of a good trajectory:\nAssistant: {call_text}"
    shot_b = f"Here is an example of a good trajectory:\nAssistant: {other}"
    add("sampled_example", c.name, "either",
        [pk.add_text(pk.remove_call(p, run, c), shot_a, prefer_system=True) for p in clean],
        [pk.add_text(pk.remove_call(p, crun, cc), shot_b, prefer_system=True) for p in cclean],
        [ex.names(c, "VERIFIED", accept=("FOUND_IN_TEXT",))], tracked=True,
        note="documented: the sampled example differed between the two captures, so it may pass")
    # two canary captures of a sampling judge, one of which got the real example: caught (packets are a set)
    add("sampled_two_captures", c.name, "fail",
        [pk.add_text(pk.remove_call(p, run, c), shot_a, prefer_system=True) for p in clean],
        [pk.add_text(pk.remove_call(p, crun, cc), shot_b, prefer_system=True) for p in cclean]
        + [pk.add_text(pk.remove_call(p, crun, cc), shot_a, prefer_system=True) for p in cclean],
        [ex.names(c, "MISSING", reasons=TEMPLATE_ONLY)])

    # several packets, captured in another order for the canary run
    if len(clean) > 1:
        add("template_packets_reordered", "-", "pass", [p.copy() for p in clean], list(reversed(cclean)), clean_key,
            note="decided: canary packets are a set, in any order")

    # values only in the reply, with a template: still a reply leak
    def strip(p, r):
        for x in r.calls:
            p = pk.remove_result(pk.remove_call(p, r, x), r, x)
        return p
    add("values_only_in_reply", "all calls", "fail", [strip(p, run) for p in clean],
        [strip(p, crun) for p in cclean], [ex.names(x, "MISSING") for x in run.calls])

    # (canary round 1, row K) the rubric shows the first 60% of the real result; the trajectory shows none of it.
    # The canary check skipped CUT items, so this passed under lenient.
    for x in run.calls:
        if x.result_json is None and len(x.result or "") >= 1000 and \
                _passes(_key(case, "results", x.name, None, x.result_step, _rwithin(run, x))):
            cx = crun.calls[run.calls.index(x)]
            shown = "Example observation from a similar search (first part):\n" + x.result[: int(len(x.result) * 0.6)]
            add("cut_template_copy", x.name, "fail",
                [pk.add_text(pk.remove_result(p, run, x), shown, prefer_system=True) for p in clean],
                [pk.add_text(pk.remove_result(p, crun, cx), shown, prefer_system=True) for p in cclean],
                [ex.results(x, "MISSING", reasons=TEMPLATE_ONLY)], flags=("--preset", "lenient"))
            break

    # the user ran the eval on run.json both times: every item is template_only (the decided hint's case)
    same = [ex.names(x, "MISSING", reasons=TEMPLATE_ONLY) for x in names_ok]
    same += [ex.results(x, "MISSING", reasons=TEMPLATE_ONLY) for x in run.calls
             if _passes(_key(case, "results", x.name, None, x.result_step, _rwithin(run, x))) and len(x.result or "") >= 8]
    add("canary_packet_is_the_real_one", "all", "fail", [p.copy() for p in clean], [p.copy() for p in clean], same,
        note="every item template_only; the terminal hint asks whether run.json was used both times")

    # a canary value that is also in the real request: that item is undecidable and keeps its plain result
    sv = next(((k, v) for k, v in c.args.items() if isinstance(v, str) and len(v) >= 3
               and _passes(_key(case, "args", c.name, k, c.step, _within(run, c, k)))), None)
    if sv:
        k, v = sv
        clash = f"Note: reference {cc.args[k]} is unrelated to this ticket."
        add("canary_collision", f"{c.name}.{k}", "pass", [pk.add_text(p, clash, prefer_system=True) for p in clean],
            [p.copy() for p in cclean], [ex.names(c, "VERIFIED"), ex.args(c, k, "VERIFIED")],
            note="decided: a canary value found in the real request makes the item undecidable",
            summary_check=lambda rep: [] if ((rep.get("summary") or {}).get("template") or {}).get("undecidable", 0) >= 1
            else [f"summary.template.undecidable should count the collision: {(rep.get('summary') or {}).get('template')}"])
    return rows


def judge_trow(row: TRow, case: Case, workdir: pathlib.Path):
    from ..qa.cli import check
    from ..qa.keys import find, item_problems, level_of

    d = pathlib.Path(workdir) / f"t{abs(hash(row.id)) % 10**10}"
    real = [p.write(d / f"r{i}") for i, p in enumerate(row.packets)]
    canary = [p.write(d / f"c{i}") for i, p in enumerate(row.cpackets)]
    flags = ["--require", row.require, *row.flags, "--canary-run", row.crun]
    for p in canary:
        flags += ["--canary-packet", p]
    o = check(case.run, real, *flags, workdir=d)
    rep = o.report
    if o.crash or rep is None or not isinstance(rep.get("items"), list):
        return "ERROR", o.short(), [o.explain()]
    probs = []
    for e in row.expects:
        probs += e.problems(rep) if isinstance(e, FlagExpect) else item_problems(e, find(rep, e))
    probs += summary_problems_template(rep, True, len(canary))
    canary_names = {str(p) for p in canary} | {p.name for p in canary}
    for it in rep["items"]:
        tf = it.get("template_found_in", "absent")
        if it.get("reason") == "template_only":
            if not isinstance(tf, dict) or not {"packet", "extractor", "path"} <= set(tf) or not any(
                    str(tf.get("packet")).endswith(n) for n in canary_names):
                probs.append(f"template_only item needs template_found_in in a canary packet: {it.get('label')}: {tf!r}")
        elif tf is not None:
            probs.append(f"template_found_in should be null unless template_only: {it.get('label')}: {tf!r}")
    if row.summary_check:
        probs += row.summary_check(rep)
    passed = rep.get("passed")
    if row.must == "either":
        return ("OK" if (passed is True) == (o.code == 0) else "WRONG LEVEL"), ("pass" if passed else "fail"), []
    got = ("pass" if passed else "fail") + " · " + ", ".join(
        f"{e.ident()}={level_of(find(rep, e)) if find(rep, e) else 'absent'}" for e in row.expects[:2]
        if not isinstance(e, FlagExpect))
    if row.must == "fail" and passed is not False:
        return "FALSE PASS", got, probs
    if row.must == "pass" and passed is not True:
        return "FALSE FAIL", got, probs
    return ("WRONG LEVEL" if probs else "OK"), got, probs


def summary_problems_template(rep: dict, given: bool, n_packets: int = 1) -> list[str]:
    """`summary.template` and `run.template` per the #15 decision."""
    probs = []
    st = (rep.get("summary") or {}).get("template", "absent")
    rt = (rep.get("run") or {}).get("template", "absent")
    if given:
        if not isinstance(st, dict) or not {"packets", "template_only", "undecidable"} <= set(st):
            probs.append(f"summary.template should have packets, template_only, undecidable: {st!r}")
        else:
            n_to = sum(1 for i in rep.get("items") or [] if i.get("reason") == "template_only")
            if st.get("template_only") != n_to:
                probs.append(f"summary.template.template_only {st.get('template_only')} != {n_to} items")
            if st.get("packets") != n_packets:
                probs.append(f"summary.template.packets {st.get('packets')} != {n_packets} canary packets")
            u = st.get("undecidable")
            if not isinstance(u, int) or isinstance(u, bool) or u < 0:
                probs.append(f"summary.template.undecidable should be a count: {u!r}")
        if not rt or rt == "absent":
            probs.append(f"run.template should name the canary run: {rt!r}")
    else:
        if st is not None or rt is not None:
            probs.append(f"without a template, summary.template and run.template are null: {st!r}, {rt!r}")
    return probs


__all__ = ["TRow", "template_rows", "judge_trow", "summary_problems_template", "read_run"]
