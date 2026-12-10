# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""python -m tests.qa97 snapshot   record today's verdicts (run on the line's BASE commit, before the fix)
   python -m tests.qa97 table      run every row and R5 pair; print the table; exit 1 on any miss
   python -m tests.qa97 table --only-misses"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
from collections import Counter

from .judge import OK, classify, message_problems, schema_problems
from .rows import all_rows
from .verdict import SNAPSHOT, load_snapshot, r5_pairs, run_pair, run_row, take_snapshot


def main(argv: list[str]) -> int:
    if argv[:1] == ["snapshot"]:
        data = take_snapshot()
        SNAPSHOT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {SNAPSHOT} ({len(data['rows'])} rows, {len(data['pairs'])} pairs, "
              f"judgeproof {data['judgeproof_version']})")
        return 0
    if argv[:1] != ["table"]:
        print(__doc__)
        return 2
    only_misses = "--only-misses" in argv
    snap = load_snapshot()
    counts, lines = Counter(), []
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for row in all_rows():
            o, run = run_row(row, d / "rows")
            status, why = classify(row, o, snap["rows"].get(row.id))
            if status == OK and row.expect == "exit2" and row.group != "R6":
                probs = message_problems(row, o, run)
                if probs:
                    status, why = "WRONG MESSAGE", "; ".join(probs)
            if status == OK:
                probs = schema_problems(o)
                if probs:
                    status, why = "SCHEMA", "; ".join(probs)
            counts[status] += 1
            if not (only_misses and status == OK):
                lines.append(f"{row.id:<70} {row.basis:<8} {row.expect:<12} exit {o.code!s:<4} {status:<15} {why}")
        for pid, argv2 in r5_pairs():
            got = run_pair(argv2, d / "pairs")
            status = OK if got == snap["pairs"].get(pid) else "VERDICT CHANGED"
            counts[status] += 1
            if not (only_misses and status == OK):
                lines.append(f"{pid:<70} {'stated':<8} {'today':<12} exit {got.get('exit')!s:<4} {status}")
    print(f"{'row':<70} {'basis':<8} {'expect':<12} {'got':<9} status")
    print("\n".join(lines))
    print(f"\n{sum(counts.values())} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return 0 if set(counts) <= {OK} else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
