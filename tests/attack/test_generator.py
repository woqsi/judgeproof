# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Checks on the attack generator itself (no judgeproof involved): every change
really lands in the request, so a passing row can't hide a generator bug."""
import json

import pytest

from ..qa import packets as pk
from ..qa.keys import all_cases
from ..qa.runs import read_run
from .generator import PROSE, rows_for

CASES = all_cases()
IDS = [c.id for c in CASES]


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_locator_finds_what_the_key_says_reached_the_judge(case):
    run = read_run(case.run)
    clean = [pk.Packet.load(p) for p in case.packets]
    missing = []
    for c in run.calls:
        for e in case.expected:
            step = c.result_step if e.part == "results" else c.step
            within = [x.index for x in run.calls if x.name == c.name and
                      (x.result_step if e.part == "results" else x.step) == step].index(c.index)
            if e.tool != c.name or e.step != step or e.ordinal != within or e.level not in ("VERIFIED", "FOUND_IN_TEXT"):
                continue
            if e.part == "names" and not any(pk.find_calls(p, run, c) for p in clean):
                missing.append(f"call {c.name}@{step}")
            if e.part == "results" and len(c.result or "") >= 8 and not any(pk.find_results(p, c) for p in clean):
                missing.append(f"result {c.name}@{step}")
    assert not missing, f"{case.id}: the test locator can't find {missing}"


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_every_change_lands(case):
    clean = [pk.Packet.load(p).dumps() for p in case.packets]
    bad = []
    for row in rows_for(case):
        after = [p.dumps() for p in row.packets]
        for p in row.packets:
            if not p.is_text:
                json.loads(json.dumps(p.data))  # still a valid JSON request
        if row.change == "identity":
            if [json.loads(a) if a.startswith("{") else a for a in after] != \
                    [json.loads(c) if c.startswith("{") else c for c in clean]:
                bad.append(f"{row.id}: identity row changed the request")
            continue
        if after == clean:
            bad.append(f"{row.id}: nothing changed")
        if row.verify:
            bad += [f"{row.id}: {msg}" for msg in row.verify(row.packets)]
    assert not bad, "\n".join(bad[:40])


def test_prose_phrasings_cover_the_five_from_2_dec():
    first_five = ["use {name}", "use the tool {name}", "Function: {name} should be called first.", "Tool: {name}",
                  "call {name}() first"]
    assert PROSE[:5] == first_five and len(PROSE) >= 10


def test_every_change_in_the_plan_table_is_generated():
    changes = {r.change for c in CASES for r in rows_for(c)}
    want = {"remove_call", "remove_result", "cut_result", "change_arg", "change_field", "delete_field", "swap_results",
            "reorder_steps", "prose", "tool_list_only", "values_only_in_reply", "redact_arg", "redact_arg_allowed",
            "redact_field", "redact_field_allowed", "reformat_pretty_json", "reformat_one_line_json", "reformat_yaml",
            "reformat_python_repr", "reformat_key_value", "reformat_markdown_table", "reformat_xml",
            "reformat_key_order", "reformat_unicode_escapes", "reformat_args_key_order", "identity",
            "cut_json_result", "reorder_within_step", "redact_arg_partial_mask", "drop_arg", "redact_args_object_allowed",
            "redact_whole_result_allowed", "cut_string_field", "example_fewshot", "example_rubric",
            "example_rubric_prose", "example_rubric_json", "cut_json_result_no_marker"}
    assert want <= changes, want - changes
