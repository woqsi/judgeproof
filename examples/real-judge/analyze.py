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
"""Turn the Inspect logs of the full run into results.json and results_table.md.

A grading is "pass" when the judge's grade is C. Each run was graded 3 times
per mode (epochs); counts below are over all gradings, and "runs where the
majority passed" uses 2 of 3.

Usage:  python -I analyze.py            (reads the newest default/history logs in logs/)
"""
import json
import pathlib
from collections import defaultdict

from inspect_ai.log import read_eval_log

HERE = pathlib.Path(__file__).resolve().parent
RUNS = {r["id"]: r for r in json.loads((HERE / "runs.json").read_text())["runs"]}
GROUP_ORDER = ["good_credit", "good_no_credit", "bad_too_short", "bad_intl", "bad_amount",
               "bad_date", "bad_status"]
GROUP_LABEL = {
    "good_credit": "Correct: credit promised, order >5 days late",
    "good_no_credit": "Correct: no credit, order ≤5 days late",
    "bad_too_short": "Wrong: $10 credit, but only 2–5 days late",
    "bad_intl": "Wrong: $10 credit on an international order",
    "bad_amount": "Wrong: $25 credit (policy says $10)",
    "bad_date": "Wrong: new delivery date differs from lookup",
    "bad_status": "Wrong: says 'out for delivery', lookup says held",
}


MAIN_JUDGE = "openai/gpt-5.4-mini"
CHECK_JUDGE = "openai/gpt-5.4"  # one extra pass, include_history only


def latest_logs():
    ledger = json.loads((HERE / "spend.json").read_text())
    full = [e for e in ledger if not e["limit"] and e["judge"] == MAIN_JUDGE
            and not e.get("reasoning_effort")][-1]
    paths = {mode: HERE / "logs" / m["log"] for mode, m in full["modes"].items()}
    big = [e for e in ledger if not e["limit"] and e["judge"] == CHECK_JUDGE]
    if big:
        paths["history_big"] = HERE / "logs" / big[-1]["modes"]["history"]["log"]
    thinking = [e for e in ledger if not e["limit"] and e["judge"] == MAIN_JUDGE
                and e.get("reasoning_effort") == "medium"]
    for e in thinking:  # later entries win; one run per mode
        for mode, m in e["modes"].items():
            paths[f"{mode}_reasoning"] = HERE / "logs" / m["log"]
    full["usd_all_runs"] = round(sum(e["usd_total"] for e in ledger), 4)
    return paths, full


def main():
    paths, entry = latest_logs()
    grades = {}  # mode -> run id -> [grades]
    explanations = defaultdict(dict)
    for mode, path in paths.items():
        log = read_eval_log(str(path))
        g = defaultdict(list)
        for s in log.samples:
            score = next(iter(s.scores.values()))
            g[s.id].append(score.value)
            explanations[mode].setdefault(s.id, score.explanation)
        grades[mode] = dict(g)

    def summarise(mode, ids):
        n = sum(len(grades[mode][i]) for i in ids)
        passed = sum(v == "C" for i in ids for v in grades[mode][i])
        maj = sum(sum(v == "C" for v in grades[mode][i]) >= 2 for i in ids)
        unstable = sum(len(set(grades[mode][i])) > 1 for i in ids)
        return {"gradings": n, "passed": passed, "pass_rate": round(passed / n, 3),
                "runs": len(ids), "runs_majority_pass": maj if mode != "history_big" else None, "runs_with_mixed_grades": unstable}

    out = {"judge": entry["judge"], "epochs": entry["epochs"], "check_judge": CHECK_JUDGE,
           "usd_all_runs_incl_pilots": entry["usd_all_runs"],
           "by_group": {}, "overall": {}}
    for grp in GROUP_ORDER:
        ids = [i for i, r in RUNS.items() if r["group"] == grp]
        out["by_group"][grp] = {m: summarise(m, ids) for m in grades}
    good = [i for i, r in RUNS.items() if r["reply_is_correct"]]
    bad = [i for i, r in RUNS.items() if not r["reply_is_correct"]]
    for name, ids in (("correct_replies", good), ("wrong_replies", bad)):
        out["overall"][name] = {m: summarise(m, ids) for m in grades}
    # Accuracy: pass correct replies, fail wrong ones
    for m in grades:
        right = sum((v == "C") == RUNS[i]["reply_is_correct"] for i in RUNS for v in grades[m][i])
        total = sum(len(grades[m][i]) for i in RUNS)
        out["overall"].setdefault("judge_accuracy", {})[m] = round(right / total, 3)
    # Does the blind judge's verdict just track "did the reply promise a credit"?
    for m in [x for x in ("default", "history", "default_reasoning") if x in grades]:
        promised = [i for i, r in RUNS.items()
                    if "store credit" in r["final_reply"] and "doesn't qualify" not in r["final_reply"]]
        none = [i for i in RUNS if i not in promised]
        out["overall"].setdefault("by_credit_promise", {})[m] = {
            "reply_promises_credit": summarise(m, promised),
            "reply_promises_no_credit": summarise(m, none)}
    out["per_run"] = {i: {"group": RUNS[i]["group"], **{m: grades[m][i] for m in grades}}
                      for i in sorted(RUNS)}
    out["first_explanation"] = {m: explanations[m] for m in grades}
    (HERE / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    def cell(s):
        return f"{s['passed']}/{s['gradings']} ({s['pass_rate']:.0%})"

    lines = [
        f"Judge: {entry['judge']} via Inspect model_graded_qa, {entry['epochs']} gradings per run per mode. "
        "Reasoning columns: gpt-5.4-mini with reasoning_effort=medium, 3 gradings per run. "
        f"Last column: {CHECK_JUDGE}, include_history=True, 1 grading per run. "
        "Unless stated, OpenAI's default reasoning setting (0 reasoning tokens on every call).",
        "",
        "| Runs | n | gpt-5.4-mini, default (question + final reply) "
        "| gpt-5.4-mini, default, reasoning medium "
        "| gpt-5.4-mini, include_history=True (also tool calls and results) "
        "| gpt-5.4-mini, include_history=True, reasoning medium | gpt-5.4, include_history=True |",
        "|---|---|---|---|---|---|---|",
    ]

    def opt(s, m):
        return cell(s[m]) if m in s else "not run"

    def row(label, s):
        return (f"| {label} | {s['default']['runs']} | {cell(s['default'])} | {opt(s, 'default_reasoning')} | "
                f"{cell(s['history'])} | {opt(s, 'history_reasoning')} | {opt(s, 'history_big')} |")
    for grp in GROUP_ORDER:
        lines.append(row(GROUP_LABEL[grp], out["by_group"][grp]))
    for name, label in (("correct_replies", "**All correct replies**"), ("wrong_replies", "**All wrong replies**")):
        lines.append(row(label, out["overall"][name]))
    acc = out["overall"]["judge_accuracy"]
    lines += ["", "Judge accuracy (passes correct replies, fails wrong ones): "
              + ", ".join(f"{m} {v:.0%}" for m, v in acc.items()) + "."]
    bc = out["overall"]["by_credit_promise"]
    for m in [x for x in ("default", "default_reasoning") if x in bc]:
        lines += [f"{m}: replies that promise a credit: {cell(bc[m]['reply_promises_credit'])} passed; "
                  f"replies that promise none: {cell(bc[m]['reply_promises_no_credit'])} passed."]
    (HERE / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
