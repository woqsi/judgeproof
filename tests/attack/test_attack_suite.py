# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The attack suite as tests: per corpus request, every generated change.

test_no_false_pass_or_false_fail is the release gate (plan 4.2): a must-fail
row that passes, a must-pass row that fails, or a row where judgeproof crashed
or wrote no report. test_right_level_and_reason is stricter: the item the
change hit must have the level, coverage and reason the contract gives.

Rows whose change starts with `example_` show the exact call only as an
example in the rubric or a few-shot block (contract v3 decision 2). They have
their own test, outside the gate: if judgeproof can't tell an example from the
real call, that goes in the README's "What it can't do".
"""
import pytest

from ..qa.keys import all_cases
from .generator import rows_for, table
from .runner import all_results, results_for

IDS = [c.id for c in all_cases()]

# Known limit (README, "What it can't do"): without a canary check, a call shown only as an example in the
# rubric or a few-shot block can't be told from the real call. These rows stay expected-fail, strictly:
# if one starts passing, or the count of passing example rows changes, CI says so.
KNOWN_LIMIT = ("known limit without a canary check: a call shown only as an example can't be told from the "
               "real one (README, \"What it can't do\"; woqsi/ops#13 item 12, #15)")
EXAMPLE_FALSE_PASSES = 31   # of 88 example rows on the 0.2.0 build (woqsi/ops#5 row 12)
_WITH_EXAMPLES = [c.id for c in all_cases() if any(r.change.startswith("example_") for r in rows_for(c))]


def _gate_rows(case_id):
    return [r for r in results_for(case_id) if not r.row.change.startswith("example_")]


@pytest.mark.parametrize("case_id", IDS)
def test_no_false_pass_or_false_fail(case_id):
    bad = [r for r in _gate_rows(case_id) if r.verdict in ("FALSE PASS", "FALSE FAIL", "ERROR")]
    if bad:
        first = bad[0]
        detail = "\n".join(first.problems[:6])
        pytest.fail(f"{len(bad)} gate miss(es) on {case_id}:\n{table(bad)}\n\nfirst miss ({first.row.id}):\n{detail}",
                    pytrace=False)


@pytest.mark.parametrize("case_id", IDS)
def test_right_level_and_reason(case_id):
    bad = [r for r in _gate_rows(case_id) if r.verdict != "OK"]
    if bad:
        lines = [f"{r.verdict:11} {r.row.change} {r.row.target}: " + "; ".join(r.problems[:3]) for r in bad[:30]]
        pytest.fail(f"{len(bad)} row(s) on {case_id} without the right answer:\n" + "\n".join(lines), pytrace=False)


@pytest.mark.parametrize("case_id", [pytest.param(cid, marks=pytest.mark.xfail(strict=True, reason=KNOWN_LIMIT))
                                     for cid in _WITH_EXAMPLES])
def test_call_shown_only_as_an_example_does_not_count(case_id):
    rows = [r for r in results_for(case_id) if r.row.change.startswith("example_")]
    bad = [r for r in rows if r.verdict != "OK"]
    if bad:
        pytest.fail(f"{len(bad)} of {len(rows)} example row(s) on {case_id} not caught (candidate known limit):\n"
                    + table(bad), pytrace=False)


def test_example_rows_known_limit_count_is_pinned():
    """The number of example rows that pass without a canary check is pinned exactly. If it changes in either
    direction, update EXAMPLE_FALSE_PASSES and the README's "What it can't do" together."""
    rows = [r for r in all_results() if r.row.change.startswith("example_")]
    false_passes = sum(1 for r in rows if r.verdict == "FALSE PASS")
    assert len(rows) == 88 and false_passes == EXAMPLE_FALSE_PASSES, (
        f"{false_passes} of {len(rows)} example rows pass without a canary check (pinned: "
        f"{EXAMPLE_FALSE_PASSES} of 88)")
