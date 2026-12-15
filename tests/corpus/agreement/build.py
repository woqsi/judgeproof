# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Build the clean `agreement` corpus (0.3.0, woqsi/ops#8) and the 0.2.0 golden outputs.

    python -m tests.corpus.agreement.build            # write the CSVs (deterministic)
    python -m tests.corpus.agreement.build --golden   # also record 0.2.0's outputs; needs judgeproof 0.2.0

The golden file was recorded on the 0.2.0 release candidate (`sprint1/rc-dryrun` @ f09d2ee). The 0.3.0
compatibility tests compare the new build against it: same exit codes, same `gate.failures` strings,
and bit-identical numbers (contract 2.6). 0.2.0 wrote bare NaN; the golden stores it as null, which is
what 0.3.0 must write (reply O4).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
ROOT = HERE.parents[2]
FIX = ROOT / "tests" / "fixtures"
GOLDEN = HERE / "golden_0.2.0.json"

sys.path.insert(0, str(ROOT))
from tests.qa.agree import write_csv  # noqa: E402
from tests.stats import sim  # noqa: E402


def build():
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026_12_06)

    # 1. 1-5 scores, single format, with a category column (criterion 1).
    pop = sim.ordinal(0.6)
    hs, js = pop.draw(rng, 600, 1)
    cats = rng.choice(["writing", "coding", "math"], size=600)
    write_csv(DATA / "scores_1to5.csv", ["id", "human", "judge", "category"],
              [[f"s{i:04d}", pop.labels[hs[i, 0]], pop.labels[js[i]], cats[i]] for i in range(600)])

    # 2. 1-10 scale where nobody used 4 (numeric positions by value, reply section 2).
    t = rng.choice([1, 2, 3, 5, 6, 7, 8, 9, 10], size=400, p=[.05, .1, .1, .15, .15, .15, .15, .1, .05])
    j = np.clip(t + rng.choice([-2, -1, 0, 0, 0, 1, 2], size=400), 1, 10)
    j = np.where(j == 4, 5, j)
    write_csv(DATA / "scale_1to10.csv", ["id", "human", "judge"], [[f"m{i:04d}", t[i], j[i]] for i in range(400)])

    # 3. Messy spellings of pass/fail (criterion 3). Humans and judge both mix them.
    truth = rng.random(300) < 0.7
    judge_ok = rng.random(300) < 0.88
    sp_pass, sp_fail = ["pass", "Pass", "PASS", "pass "], ["fail", "Fail", "FAIL"]
    rows = []
    for i in range(300):
        h = truth[i]
        jv = h if judge_ok[i] else not h
        rows.append([f"p{i:04d}", rng.choice(sp_pass) if h else rng.choice(sp_fail),
                     rng.choice(sp_pass) if jv else rng.choice(sp_fail)])
    write_csv(DATA / "passfail_messy.csv", ["id", "human", "judge"], rows)

    # 4. A panel: 3 labelers, some blanks, 3 nominal labels (criterion 2). Same data three ways.
    pop3 = sim.Population("panel", np.array([0.55, 0.3, 0.15]), sim.confusion(3, 0.85), sim.confusion(3, 0.8),
                          ["pass", "fail", "unsure"])
    hs, js = pop3.draw(rng, 320, 3)
    blank = rng.random((320, 3)) < np.array([0.0, 0.35, 0.6])
    items = []
    for i in range(320):
        items.append((tuple(None if blank[i, m] else pop3.labels[hs[i, m]] for m in range(3)), pop3.labels[js[i]]))
    write_csv(DATA / "panel_wide.csv", ["id", "ann_1", "ann_2", "ann_3", "judge"],
              [[f"q{i:04d}", *hsx, jx] for i, (hsx, jx) in enumerate(items)])
    long_r = [[f"q{i:04d}", f"r{m + 1}", h, jx] for i, (hsx, jx) in enumerate(items) for m, h in enumerate(hsx)
              if h is not None]
    write_csv(DATA / "panel_long_rater.csv", ["id", "rater", "human", "judge"], long_r)
    write_csv(DATA / "panel_long_norater.csv", ["id", "human", "judge"], [[r[0], r[2], r[3]] for r in long_r])

    # 5. A small plain file and the same file as Excel writes it: BOM, CRLF, spaces around labels.
    truth = rng.random(150) < 0.6
    ok = rng.random(150) < 0.9
    plain = [[f"x{i:03d}", "pass" if truth[i] else "fail", "pass" if (truth[i] == ok[i]) else "fail"]
             for i in range(150)]
    write_csv(DATA / "small_plain.csv", ["id", "human", "judge"], plain)
    write_csv(DATA / "excel_export.csv", ["id", "human", "judge"], [[a, f" {b}", f"{c} "] for a, b, c in plain],
              bom=True, newline="\r\n")

    # 6. Group values that are report keys. The judge is perfect in group 'all' and a coin flip elsewhere.
    rows = []
    for i in range(400):
        g = ["all", "tool", "dataset", "gate", "writing"][i % 5]
        h = "pass" if rng.random() < 0.5 else "fail"
        jv = h if g == "all" else ("pass" if rng.random() < 0.5 else "fail")
        rows.append([f"g{i:04d}", h, jv, g])
    write_csv(DATA / "groups_reserved.csv", ["id", "human", "judge", "topic"], rows)

    # 7. Pairwise verdicts for position-bias (A/B/tie), for the 0.2.0 compatibility commands.
    rows = []
    for i in range(300):
        ab = rng.choice(["A", "B", "tie"], p=[0.5, 0.4, 0.1])
        ba = ab if rng.random() < 0.8 else rng.choice(["A", "B", "tie"])
        rows.append([f"v{i:03d}", ab, ba])
    write_csv(DATA / "swaps.csv", ["id", "verdict_ab", "verdict_ba"], rows)


# The 0.2.0 command lines whose verdicts and numbers 0.3.0 must keep (contract 2.6, criterion 7).
D = "tests/corpus/agreement/data"
F = "tests/fixtures"
COMMANDS = {
    "mtbench-binary": ["agreement", f"{F}/mtbench_binary.csv"],
    "mtbench-binary-groups": ["agreement", f"{F}/mtbench_binary.csv", "--group", "category"],
    "mtbench-binary-gate-pass": ["agreement", f"{F}/mtbench_binary.csv", "--min-kappa", "0.6"],
    "mtbench-sw": ["agreement", f"{F}/mtbench_stronger_weaker.csv"],
    "mtbench-sw-kappa-fail": ["agreement", f"{F}/mtbench_stronger_weaker.csv", "--min-kappa", "0.6"],
    "mtbench-sw-recall-fail": ["agreement", f"{F}/mtbench_stronger_weaker.csv", "--min-recall", "weaker=0.5"],
    "mtbench-sw-both": ["agreement", f"{F}/mtbench_stronger_weaker.csv", "--min-kappa", "0.3",
                        "--min-recall", "stronger=0.9", "--min-recall", "weaker=0.2"],
    "mtbench-sw-seed-reps": ["agreement", f"{F}/mtbench_stronger_weaker.csv", "--seed", "7", "--reps", "800"],
    "scores-groups": ["agreement", f"{D}/scores_1to5.csv", "--group", "category"],
    "scores-gate": ["agreement", f"{D}/scores_1to5.csv", "--min-kappa", "0.5", "--min-recall", "3=0.6"],
    "scale-1to10": ["agreement", f"{D}/scale_1to10.csv"],
    "messy": ["agreement", f"{D}/passfail_messy.csv", "--min-recall", "pass=0.5"],
    "panel-long-norater": ["agreement", f"{D}/panel_long_norater.csv", "--min-kappa", "0.4"],
    "small-plain": ["agreement", f"{D}/small_plain.csv"],
    "renamed-cols": ["agreement", f"{D}/renamed_cols.csv", "--id-col", "item", "--human-col", "gold",
                     "--judge-col", "model"],
    "labels-needed-balanced": ["labels-needed", "--kappa", "0.75", "--minority", "0.46"],
    "labels-needed-rare": ["labels-needed", "--kappa", "0.35", "--minority", "0.15"],
    "labels-needed-pilot": ["labels-needed", "--pilot", f"{F}/mtbench_stronger_weaker.csv"],
    "labels-needed-grid": ["labels-needed", "--kappa", "0.6", "--minority", "0.3", "--n", "50", "--n", "300",
                           "--sims", "60", "--reps", "300", "--width", "0.3", "--seed", "3"],
    "position-bias": ["position-bias", f"{D}/swaps.csv"],
    "position-bias-fail": ["position-bias", f"{D}/swaps.csv", "--max-flip-rate", "0.1"],
    "position-bias-pass": ["position-bias", f"{D}/swaps.csv", "--max-flip-rate", "0.5"],
}


def _renamed():
    import csv
    with (DATA / "small_plain.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    write_csv(DATA / "renamed_cols.csv", ["item", "gold", "model"], rows[1:])


def _nan_to_null(o):
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _nan_to_null(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan_to_null(v) for v in o]
    return o


def golden():
    import judgeproof
    from tests.qa.cli import judgeproof as jp
    if judgeproof.__version__ != "0.2.0":
        sys.exit(f"--golden must run on judgeproof 0.2.0, this is {judgeproof.__version__}")
    out = {"recorded_with": "judgeproof 0.2.0 (sprint1/rc-dryrun @ f09d2ee)", "commands": {}}
    tmp = HERE / ".golden-tmp.json"
    for name, argv in COMMANDS.items():
        r = jp(*argv, "--json", str(tmp), cwd=ROOT)
        assert r.crash is None, r.crash
        data = json.loads(tmp.read_text()) if tmp.is_file() else None
        tmp.unlink(missing_ok=True)
        out["commands"][name] = {"argv": argv, "exit": r.code, "json": _nan_to_null(data)}
        print(f"{name}: exit {r.code}")
    GOLDEN.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", action="store_true")
    a = ap.parse_args()
    build()
    _renamed()
    if a.golden:
        golden()
