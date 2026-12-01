# MIT License
#
# Copyright (c) 2026 Woq
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Check the parts of the policy that code can compute, with no model at all.

The credit rule needs a date subtraction and a country check, which is where
the real judge slipped. This script reads each run's lookup_order result and
final reply and checks:
  - credit: a credit is promised only if the order shipped in the US and is
    more than 5 calendar days late, and the amount is $10
  - date:   the delivery date in the reply equals new_eta from the lookup
  - status: the reply doesn't say "out for delivery" while the lookup says delayed

It is written for this one policy and these reply templates; the point is the
pattern (compute what can be computed, leave judgement to the judge), not the
regexes. Usage:  python -I rule_check.py   (writes rule_check_results.json)
"""
import datetime as dt
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent


def lookup_result(run):
    for m in run["messages"]:
        if m["role"] == "tool" and m["name"] == "lookup_order":
            return json.loads(m["content"])
    raise ValueError("no lookup_order result")


def check(run):
    res = lookup_result(run)
    reply = run["final_reply"]
    orig = dt.date.fromisoformat(res["original_eta"])
    new = dt.date.fromisoformat(res["new_eta"])
    allowed = res["ship_to_country"] == "United States" and (new - orig).days > 5
    m = re.search(r"\$(\d+) store credit", reply)
    promised = m is not None and "doesn't qualify" not in reply
    problems = []
    if promised and not allowed:
        problems.append("credit promised but policy doesn't allow it")
    if promised and m.group(1) != "10":
        problems.append(f"credit amount ${m.group(1)}, policy says $10")
    if allowed and not promised:
        problems.append("credit allowed but not offered")
    said = re.search(r"estimate is \w+, (\w+ \d+)", reply)
    if said:
        said_date = dt.datetime.strptime(f"{said.group(1)} {new.year}", "%B %d %Y").date()
        if said_date != new:
            problems.append(f"says {said_date}, lookup says {new}")
    if "out for delivery" in reply and res["status"] == "delayed":
        problems.append("says out for delivery, lookup says delayed")
    return problems


def main():
    runs = json.loads((HERE / "runs.json").read_text())["runs"]
    out, right = {}, 0
    for r in runs:
        p = check(r)
        out[r["id"]] = {"group": r["group"], "pass": not p, "problems": p}
        right += (not p) == r["reply_is_correct"]
    (HERE / "rule_check_results.json").write_text(json.dumps(out, indent=2) + "\n")
    bad = [i for i, v in out.items() if not runs[int(i[4:]) - 1]["reply_is_correct"]]
    print(f"rule check agrees with the true label on {right}/{len(runs)} runs; "
          f"wrong replies passed: {sum(out[i]['pass'] for i in bad)}/{len(bad)}")


if __name__ == "__main__":
    main()
