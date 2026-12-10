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
"""DeepEval: send the hand-written run through TaskCompletionMetric, its agent judge.

Two documented routes, each captured under its own label:
  deepeval-testcase  an LLMTestCase that lists the tool calls (tools_called)
  deepeval-trace     a traced agent (@observe spans), evaluated with evals_iterator,
                     the route DeepEval's docs recommend for agents

The judge is DeepEval's own OpenAI client (GPTModel) with its default model name;
only the base URL is changed, to the local fake judge.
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

from deepeval.dataset import EvaluationDataset, Golden  # noqa: E402
from deepeval.metrics import TaskCompletionMetric  # noqa: E402
from deepeval.models import GPTModel  # noqa: E402
from deepeval.models.llms.constants import DEFAULT_GPT_MODEL  # noqa: E402
from deepeval.test_case import LLMTestCase, ToolCall  # noqa: E402
from deepeval.tracing import observe  # noqa: E402


def judge(label: str) -> GPTModel:
    return GPTModel(model=DEFAULT_GPT_MODEL, base_url=f"{FAKE}/{label}/v1", api_key="sk-local-fake-judge")


def tool_output(call):
    """What the tool function returned: a dict for the order lookup, text for the article."""
    try:
        return json.loads(call["result"])
    except json.JSONDecodeError:
        return call["result"]


def run_testcase() -> float:
    test_case = LLMTestCase(
        input=PARTS["user"],
        actual_output=PARTS["final_reply"],
        tools_called=[
            ToolCall(name=c["name"], input_parameters=c["arguments"], output=tool_output(c)) for c in CALLS
        ],
    )
    metric = TaskCompletionMetric(model=judge("deepeval-testcase"), async_mode=False)
    return metric.measure(test_case)


# --- traced agent: replays the hand-written run's decisions, no model involved ---

@observe(type="tool")
def lookup_order(order_id: str, account_id: str):
    return tool_output(CALLS[0])


@observe(type="tool")
def search_help_center(query: str, max_results: int = 1):
    return tool_output(CALLS[1])


@observe(type="agent")
def support_agent(user_message: str) -> str:
    lookup_order(**CALLS[0]["arguments"])
    search_help_center(**CALLS[1]["arguments"])
    return PARTS["final_reply"]


def run_trace() -> None:
    dataset = EvaluationDataset(goldens=[Golden(input=PARTS["user"])])
    metric = TaskCompletionMetric(model=judge("deepeval-trace"), async_mode=False)
    for golden in dataset.evals_iterator(metrics=[metric]):
        support_agent(golden.input)


if __name__ == "__main__":
    import deepeval

    print("deepeval", deepeval.__version__, "judge model name:", DEFAULT_GPT_MODEL)
    print("testcase score:", run_testcase())
    run_trace()
    print("done")
