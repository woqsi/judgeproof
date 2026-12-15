# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Record what judgeproof 0.3.0 writes, for the 0.3.1 behaviour diff (woqsi/ops#45, section 2.6).

    python -m tests.corpus.compat031.build     # needs judgeproof 0.3.0 (the RC, sprint2/attack @ 01e9ca8)

Covers every command line in tests/corpus/agreement/build.py (agreement, labels-needed, position-bias),
the 0.3.0 additions (weights, a panel with the human baseline, a regression baseline, groups), and
`input check` on every answer-keyed request in the corpus (default preset and --preset strict).
0.3.1 may change only the strings listed in section 2.6 of the decided contract.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parents[2]
GOLDEN = HERE / "golden_0.3.0.json"
# The golden names no local path: the "wrote <file>" line records this placeholder for the --json file.
JSON_PATH = "<--json path>"
sys.path.insert(0, str(ROOT))

from tests.corpus.agreement.build import COMMANDS as AGREEMENT_020  # noqa: E402
from tests.qa.cli import judgeproof as run_cli  # noqa: E402
from tests.qa.keys import all_cases  # noqa: E402

D = "tests/corpus/agreement/data"
F = "tests/fixtures"
EXTRA_030 = {
    "v3-weights": ["agreement", f"{D}/scores_1to5.csv", "--weights", "quadratic", "--label-order", "1,2,3,4,5",
                   "--min-weighted-kappa", "0.5"],
    "v3-panel": ["agreement", f"{D}/panel_wide.csv", "--human-col", "ann_1", "--human-col", "ann_2", "--human-col",
                 "ann_3", "--within-humans", "0.2"],
    "v3-long-rater": ["agreement", f"{D}/panel_long_rater.csv", "--rater-col", "rater"],
    "v3-messy-ignore-case": ["agreement", f"{D}/passfail_messy.csv", "--ignore-case", "--min-recall", "pass=0.5",
                             "--gate-basis", "lower"],
    "v3-groups-reserved": ["agreement", f"{D}/groups_reserved.csv", "--group", "topic", "--min-kappa", "0.6"],
    "v3-confidence": ["agreement", f"{F}/mtbench_stronger_weaker.csv", "--confidence", "0.9", "--min-precision",
                      "weaker=0.2"],
    "v3-tiny-tail": ["agreement", f"{F}/mtbench_stronger_weaker.csv", "--reps", "1999"],
    "v3-no-disagreement-50": ["agreement", "tests/corpus/compat031/no_disagreement_50.csv"],
    "pb-reps-1000": ["position-bias", f"{D}/swaps.csv", "--reps", "1000"],
    "pb-reps-50": ["position-bias", f"{D}/swaps.csv", "--reps", "50"],
}


def _input_commands():
    out = {}
    for case in all_cases():
        rel_run = str(pathlib.Path(case.run).relative_to(ROOT))
        packets = []
        for p in case.packets:
            packets += ["--packet", str(pathlib.Path(p).relative_to(ROOT))]
        out[f"input-{case.id}"] = ["input", "check", "--run", rel_run, *packets]
        out[f"input-{case.id}-strict"] = ["input", "check", "--run", rel_run, *packets, "--preset", "strict"]
    return out


def commands():
    return {**AGREEMENT_020, **EXTRA_030, **_input_commands()}


def main():
    import judgeproof

    if judgeproof.__version__ != "0.3.0":
        sys.exit(f"record on judgeproof 0.3.0, this is {judgeproof.__version__}")
    (HERE / "no_disagreement_50.csv").write_text(
        "id,human,judge\n" + "".join(f"n{i:02d},{'pass' if i % 3 else 'fail'},{'pass' if i % 3 else 'fail'}\n"
                                     for i in range(50)), encoding="utf-8")
    out = {"recorded_with": "judgeproof 0.3.0 (sprint2/attack @ 01e9ca8)", "commands": {}}
    tmp = HERE / ".tmp.json"
    for name, argv in commands().items():
        r = run_cli(*argv, "--json", str(tmp), cwd=ROOT)
        assert r.crash is None, (name, r.crash)
        data = json.loads(tmp.read_text()) if tmp.is_file() else None
        tmp.unlink(missing_ok=True)
        stdout = r.stdout.replace(f"wrote {tmp}", f"wrote {JSON_PATH}")
        out["commands"][name] = {"argv": argv, "exit": r.code, "json": data, "stdout": stdout}
        print(f"{name}: exit {r.code}")
    GOLDEN.write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
