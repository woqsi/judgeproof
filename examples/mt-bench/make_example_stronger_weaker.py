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
"""
Relabel example.csv as "did the stronger model win?" (RESULTS.md, section 4).

Each id is q<question>-t<turn>-<model A>-vs-<model B>. A label "A" becomes
"stronger" when model A ranks above model B by expert win rate (the ranking
analysis.py stores in results.json), otherwise "weaker"; the same for "B".

    python -I make_example_stronger_weaker.py

Writes example_stronger_weaker.csv next to this file. Run analysis.py first.
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

results = json.loads((HERE / "results.json").read_text())
ranking = results["4_accuracy_trap"]["stronger_model_framing"]["ranking_by_expert_win_rate"]
rank = {model: i for i, model in enumerate(ranking)}  # 0 = strongest

with open(HERE / "example.csv", newline="") as f:
    rows = list(csv.DictReader(f))

out = []
for r in rows:
    _, _, models = r["id"].split("-", 2)  # drop "q<n>" and "t<n>"
    a, b = models.split("-vs-")
    a_is_stronger = rank[a] < rank[b]

    def relabel(label):
        return "stronger" if (label == "A") == a_is_stronger else "weaker"

    out.append({**r, "human": relabel(r["human"]), "judge": relabel(r["judge"])})

with open(HERE / "example_stronger_weaker.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(out)
print(f"wrote {len(out)} rows to example_stronger_weaker.csv")
