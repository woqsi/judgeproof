# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Runs attack rows against judgeproof once per session and keeps the results,
so the gate test, the level test and the printed table share one run."""
from __future__ import annotations

import os
import pathlib
import tempfile

from ..qa.keys import all_cases
from .generator import RowResult, judge_row, rows_for, table

_RESULTS: dict[str, list[RowResult]] = {}
_CASES = {c.id: c for c in all_cases()}
_WORK: list[pathlib.Path] = []


def _workdir() -> pathlib.Path:
    if not _WORK:
        _WORK.append(pathlib.Path(tempfile.mkdtemp(prefix="judgeproof-attack-")))
    return _WORK[0]


def results_for(case_id: str) -> list[RowResult]:
    if case_id not in _RESULTS:
        case = _CASES[case_id]
        base = _workdir() / case_id.replace("/", "__")
        _RESULTS[case_id] = [judge_row(r, case, base) for r in rows_for(case)]
    return _RESULTS[case_id]


def all_results() -> list[RowResult]:
    return [r for cid in _CASES for r in results_for(cid)]


def collected() -> list[RowResult]:
    return [r for cid in _CASES if cid in _RESULTS for r in _RESULTS[cid]]


def write_table(path: str | None = None) -> str:
    text = table(collected())
    path = path or os.environ.get("JUDGEPROOF_ATTACK_TABLE")
    if path:
        pathlib.Path(path).write_text(text + "\n", encoding="utf-8")
    return text
