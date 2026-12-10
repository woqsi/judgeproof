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
"""Arize Phoenix: grade the hand-written run with phoenix-evals' three tool-calling evaluators.

These evaluators take named text fields that YOU fill in (as in their docstring
examples). We fill each field with everything the run has for it, in the
docstrings' format, to check what each evaluator's prompt asks for and that
Phoenix passes it on intact:

  phoenix-tool-selection   ToolSelectionEvaluator      input, available_tools, tool_selection
  phoenix-tool-invocation  ToolInvocationEvaluator     input, available_tools, tool_selection
  phoenix-tool-response    ToolResponseHandlingEvaluator  input, tool_call, tool_result, output

The judge is phoenix-evals' LLM wrapper (OpenAI provider, the model named in its
docstrings) with only the base URL changed to the local fake judge.
"""
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
# FIVE_TOOLS_RUN: another run file to replay, e.g. a canary run (judgeproof input canary)
RUN = json.loads(pathlib.Path(os.environ.get("FIVE_TOOLS_RUN") or HERE.parent.parent / "run" / "support_run.json")
                 .read_text())
PARTS = RUN["parts"]
CALLS = PARTS["calls"]
FAKE = os.environ.get("FAKE_JUDGE_URL", "http://127.0.0.1:8765")

from phoenix.evals import LLM  # noqa: E402
from phoenix.evals.metrics.tool_invocation import ToolInvocationEvaluator  # noqa: E402
from phoenix.evals.metrics.tool_response_handling import ToolResponseHandlingEvaluator  # noqa: E402
from phoenix.evals.metrics.tool_selection import ToolSelectionEvaluator  # noqa: E402


def judge(label: str) -> LLM:
    return LLM(provider="openai", model="gpt-4o-mini", base_url=f"{FAKE}/{label}/v1", api_key="sk-local-fake-judge")


def call_text(call) -> str:
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in call["arguments"].items())
    return f"{call['name']}({args})"


TOOLS_JSON = json.dumps([t["function"] for t in RUN["tools"]], indent=2)
SELECTION = "\n".join(call_text(c) for c in CALLS)
INPUT = f"User: {PARTS['user']}"


def run():
    results = {}
    results["selection"] = ToolSelectionEvaluator(llm=judge("phoenix-tool-selection")).evaluate(
        {"input": INPUT, "available_tools": TOOLS_JSON, "tool_selection": SELECTION}
    )
    results["invocation"] = ToolInvocationEvaluator(llm=judge("phoenix-tool-invocation")).evaluate(
        {"input": INPUT, "available_tools": TOOLS_JSON, "tool_selection": SELECTION}
    )
    results["response"] = ToolResponseHandlingEvaluator(llm=judge("phoenix-tool-response")).evaluate(
        {
            "input": PARTS["user"],
            "tool_call": SELECTION,
            "tool_result": "\n\n".join(c["result"] for c in CALLS),
            "output": PARTS["final_reply"],
        }
    )
    return results


if __name__ == "__main__":
    from importlib.metadata import version

    print("arize-phoenix-evals", version("arize-phoenix-evals"))
    for name, scores in run().items():
        print(name, [(s.label, s.score) for s in scores])
