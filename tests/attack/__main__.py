# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""python -m tests.attack [--only-misses] [--out FILE]: run the attack suite and print the table.
Exit 1 on any false pass, false fail or error."""
import argparse
import sys

from .generator import table
from .runner import all_results

ap = argparse.ArgumentParser(prog="python -m tests.attack")
ap.add_argument("--only-misses", action="store_true", help="print only rows that are not OK")
ap.add_argument("--out", help="also write the full table to this file")
a = ap.parse_args()
res = all_results()
print(table(res, only_bad=a.only_misses))
if a.out:
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(table(res) + "\n")
sys.exit(1 if any(r.verdict in ("FALSE PASS", "FALSE FAIL", "ERROR") for r in res) else 0)
