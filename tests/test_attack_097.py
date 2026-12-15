# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""woqsi/ops#97: run data the reader didn't read must never pass. Rows R1-R6, built by QA from the
coordinator's decision only (see tests/qa97/rows.py for the decision and tests/qa97/README.md for the groups).

- test_row: the outcome the decision asks for (exit 2, today's verdict, today's verdict plus the hosted-tool
  warning, or the legacy call read and checked).
- test_error_message: the error text rules (Product's messages, adopted): kept apart so a wording miss can't hide
  behind, or be mistaken for, a false pass.
- test_report_schema: any report written still validates against the shipped schema (`warnings` included).
- test_behaviour_diff (R5): zero verdict changes on the corpus, five-tools and MT-Bench against today.json.
"""
from __future__ import annotations

import pytest

from .qa.floats import close
from .qa97.judge import OK, classify, message_problems, schema_problems
from .qa97.rows import all_rows
from .qa97.verdict import load_snapshot, r5_pairs, run_pair, run_row

ROWS = all_rows()
SNAP = load_snapshot()


def _ids(rows):
    return [r.id for r in rows]


def _param(rows):
    """`proposed` rows wait for a coordinator decision: they run as expected failures until then."""
    return [pytest.param(r, id=r.id, marks=pytest.mark.xfail(reason="proposed, awaiting decision", strict=False))
            if r.basis == "proposed" else pytest.param(r, id=r.id) for r in rows]


@pytest.mark.parametrize("row", _param(ROWS))
def test_row(row, tmp_path):
    o, _ = run_row(row, tmp_path)
    status, why = classify(row, o, SNAP["rows"].get(row.id))
    assert status == OK, f"{status} [{row.basis}]: {why}\n{row.note}\n{o.explain()}"


MESSAGE_ROWS = [r for r in ROWS if r.expect == "exit2" and r.group != "R6"]


@pytest.mark.parametrize("row", _param(MESSAGE_ROWS))
def test_error_message(row, tmp_path):
    o, run = run_row(row, tmp_path)
    if o.code != 2:
        pytest.skip(f"exit {o.code}: test_row reports it")
    probs = message_problems(row, o, run)
    assert not probs, "\n".join(probs) + "\n--- stderr ---\n" + o.stderr


REPORT_ROWS = [r for r in ROWS if r.expect != "exit2"]


@pytest.mark.parametrize("row", REPORT_ROWS, ids=_ids(REPORT_ROWS))
def test_report_schema(row, tmp_path):
    o, _ = run_row(row, tmp_path)
    probs = schema_problems(o)
    assert not probs, "\n".join(probs)


PAIRS = r5_pairs()


def _contains(old, new) -> bool:
    """Every key and value of `old` is in `new` (lists element by element). A float may differ in its last bits
    between CPython builds (tests/qa/floats.py, woqsi/ops#113)."""
    if isinstance(old, dict):
        return isinstance(new, dict) and all(k in new and _contains(v, new[k]) for k, v in old.items())
    if isinstance(old, list):
        return isinstance(new, list) and len(old) == len(new) and all(map(_contains, old, new))
    return close(old, new)


@pytest.mark.parametrize("pid,argv", PAIRS, ids=[p[0] for p in PAIRS])
def test_behaviour_diff(pid, argv, tmp_path):
    got = run_pair(argv, tmp_path)
    want = SNAP["pairs"].get(pid)
    if argv[0] == "agreement" and want is not None:
        # Merge-forward allowance (Eng, merge/0.3, for QA to confirm): 0.3.0's agreement report adds fields
        # (settings, schema_version, human_baseline, ...); its contract keeps every 0.2.0 field equal. So on
        # the 0.3 line the 0.2.0 report must be contained, unchanged, in the new one.
        assert got["exit"] == want["exit"] and got["crash"] == want["crash"], f"{pid}: exit changed"
        assert _contains(want.get("report"), got.get("report")), f"{pid}: a 0.2.0 field changed (today.json)"
        return
    assert got == want, f"{pid}: verdict changed against the base commit (today.json)"
