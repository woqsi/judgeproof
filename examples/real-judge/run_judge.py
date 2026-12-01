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
"""Grade the 40 runs in runs.json with a real OpenAI judge, through Inspect.

Each run is graded by Inspect's model_graded_qa scorer twice:
  default   model_graded_qa()                       the judge sees the customer's
                                                    question and the final reply
  history   model_graded_qa(include_history=True)   the judge also sees the tool
                                                    calls and their results,
                                                    including the policy article
Same judge model, same criterion, same template. Nothing else changes.

A replay solver puts each run's messages into the task state, as an Inspect
agent would have left them (the same approach as ../five-tools/tools/inspect).

Usage:
  python -I run_judge.py --limit 2 --epochs 1      pilot, prints the cost
  python -I run_judge.py --epochs 3                full run (--max-usd caps the cost)

The OpenAI key is read from the environment, or from the OPENAI_API_KEY line of
the file named by ENV_FILE. It is never printed or written anywhere.
"""
import argparse
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DATA = json.loads((HERE / "runs.json").read_text())
JUDGE = os.environ.get("JUDGE_MODEL", "openai/gpt-5.4-mini")  # e.g. openai/gpt-5.4
# Reasoning effort for the judge ("none", "low", "medium", "high"). Unset means
# OpenAI's default for the model, which for gpt-5.4 and gpt-5.4-mini gave 0
# reasoning tokens on every call in our runs.
REASONING = os.environ.get("JUDGE_REASONING") or None
# USD per 1M tokens, from OpenAI's model pages (checked 2026-12-01).
PRICES = {
    "openai/gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "openai/gpt-5.4": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
}
PRICE = PRICES[JUDGE]


def load_key():
    if os.environ.get("OPENAI_API_KEY"):
        return
    env_file = os.environ.get("ENV_FILE")
    if not env_file:
        raise SystemExit("set OPENAI_API_KEY or ENV_FILE")
    for line in pathlib.Path(env_file).read_text().splitlines():
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
            return
    raise SystemExit("no OPENAI_API_KEY line in ENV_FILE")


load_key()

from inspect_ai import Task, eval  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.model import (  # noqa: E402
    GenerateConfig,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import model_graded_qa  # noqa: E402
from inspect_ai.solver import Generate, TaskState, solver  # noqa: E402
from inspect_ai.tool import ToolCall  # noqa: E402


def to_inspect(messages):
    out = []
    for m in messages:
        if m["role"] == "system":
            out.append(ChatMessageSystem(content=m["content"]))
        elif m["role"] == "user":
            out.append(ChatMessageUser(content=m["content"]))
        elif m["role"] == "assistant":
            calls = [
                ToolCall(id=c["id"], function=c["function"]["name"],
                         arguments=json.loads(c["function"]["arguments"]))
                for c in m.get("tool_calls") or []
            ]
            out.append(ChatMessageAssistant(content=m["content"] or "", tool_calls=calls or None))
        elif m["role"] == "tool":
            out.append(ChatMessageTool(content=m["content"], tool_call_id=m["tool_call_id"],
                                       function=m["name"]))
    return out


@solver
def replay_run():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        run = RUNS[state.sample_id]
        state.messages = to_inspect(run["messages"])
        state.output = ModelOutput.from_content(model="mockllm/model", content=run["final_reply"])
        return state

    return solve


RUNS = {r["id"]: r for r in DATA["runs"]}


def judge_model():
    if REASONING:
        return get_model(JUDGE, config=GenerateConfig(reasoning_effort=REASONING))
    return get_model(JUDGE)


def task(limit, epochs, **scorer_args):
    runs = DATA["runs"]
    if limit:  # pilot: take runs spread across the groups
        runs = runs[:: max(1, len(runs) // limit)][:limit]
    samples = [
        Sample(id=r["id"], input=r["user"], target=r["criterion"],
               metadata={"group": r["group"], "reply_is_correct": r["reply_is_correct"]})
        for r in runs
    ]
    return Task(dataset=samples, solver=replay_run(),
                scorer=model_graded_qa(model=judge_model(), **scorer_args), epochs=epochs)


def cost(usage):
    total = 0.0
    for u in usage.values():
        cached = u.input_tokens_cache_read or 0
        total += (u.input_tokens - cached) * PRICE["input"] / 1e6
        total += cached * PRICE["cached_input"] / 1e6
        total += u.output_tokens * PRICE["output"] / 1e6
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--mode", choices=["default", "history"], default="")
    ap.add_argument("--log-dir", default=str(HERE / "logs"))
    ap.add_argument("--max-usd", type=float, default=2.0,
                    help="cost cap in USD: don't start if the estimate from the pilot is above this (default 2)")
    args = ap.parse_args()

    ledger_path = HERE / "spend.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    pilots = [e for e in ledger if e["usd_per_call"] and e["judge"] == JUDGE
              and e.get("reasoning_effort") == REASONING]
    if not args.limit:
        if not pilots:
            raise SystemExit("run a pilot first (--limit 2) so the cost can be estimated")
        modes = [m for m in ("default", "history") if not args.mode or m == args.mode]
        per_call = {m: max(e["usd_per_call"][m] for e in pilots if m in e["usd_per_call"]) for m in modes}
        n = len(DATA["runs"]) * args.epochs
        est = n * sum(per_call.values())
        print(f"estimated cost: ${est:.2f} for {n} gradings per mode")
        if est > args.max_usd:
            raise SystemExit(f"estimate ${est:.2f} is above --max-usd {args.max_usd}; not starting")

    entry = {"judge": JUDGE, "reasoning_effort": REASONING, "limit": args.limit, "epochs": args.epochs, "modes": {}, "usd_per_call": {}}
    for mode, scorer_args in (("default", {}), ("history", {"include_history": True})):
        if args.mode and mode != args.mode:
            continue
        logs = eval(task(args.limit, args.epochs, **scorer_args), model="mockllm/model",
                    log_dir=args.log_dir, display="none", max_connections=8,
                    tags=[f"mode={mode}"], metadata={"mode": mode})
        log = logs[0]
        usage = log.stats.model_usage
        usd = cost(usage)
        calls = len(log.samples or []) or 1
        entry["modes"][mode] = {
            "status": log.status, "log": pathlib.Path(log.location).name,
            "usage": {m: u.model_dump(exclude_none=True) for m, u in usage.items()},
            "usd": round(usd, 4),
        }
        entry["usd_per_call"][mode] = usd / calls
        print(f"{mode}: {log.status}, {calls} gradings, ${usd:.4f}")
        if log.status != "success":
            print(log.error)
    entry["usd_total"] = round(sum(m["usd"] for m in entry["modes"].values()), 4)
    if not args.limit:
        entry["usd_per_call"] = {}  # only pilots feed the estimate
    ledger.append(entry)
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    spent = sum(e["usd_total"] for e in ledger)
    print(f"this run: ${entry['usd_total']:.4f}; all runs so far: ${spent:.4f}")


if __name__ == "__main__":
    main()
