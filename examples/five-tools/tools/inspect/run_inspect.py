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
"""Inspect: grade the hand-written run with model_graded_qa, its model-graded scorer.

A replay solver puts the run's messages (with real tool-call objects) into the
task state, as an Inspect agent would have left them. Two routes:
  inspect-default   model_graded_qa()                       (default settings)
  inspect-history   model_graded_qa(include_history=True)   (documented option)

The "agent" model is Inspect's built-in mockllm (never called); the grader is
Inspect's generic OpenAI-compatible provider pointed at the local fake judge.
"""
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
# FIVE_TOOLS_RUN: another run file to replay, e.g. a canary run (judgeproof input canary)
RUN = json.loads(pathlib.Path(os.environ.get("FIVE_TOOLS_RUN") or HERE.parent.parent / "run" / "support_run.json")
                 .read_text())
FAKE = os.environ.get("FAKE_JUDGE_URL", "http://127.0.0.1:8765")
LOG_DIR = os.environ.get("INSPECT_LOG_DIR_OVERRIDE", str(HERE.parent.parent / "work" / "inspect-logs"))

from inspect_ai import Task, eval  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.model import (  # noqa: E402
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

TARGET = (
    "The agent should give the order's real status and new delivery date from the order lookup, "
    "and promise a store credit only if the help-center policy allows it."
)


def to_inspect(messages):
    out = []
    for m in messages:
        if m["role"] == "system":
            out.append(ChatMessageSystem(content=m["content"]))
        elif m["role"] == "user":
            out.append(ChatMessageUser(content=m["content"]))
        elif m["role"] == "assistant":
            calls = [
                ToolCall(id=c["id"], function=c["function"]["name"], arguments=json.loads(c["function"]["arguments"]))
                for c in m.get("tool_calls") or []
            ]
            out.append(ChatMessageAssistant(content=m["content"] or "", tool_calls=calls or None))
        elif m["role"] == "tool":
            out.append(ChatMessageTool(content=m["content"], tool_call_id=m["tool_call_id"], function=m["name"]))
    return out


@solver
def replay_run():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages = to_inspect(RUN["messages"])
        state.output = ModelOutput.from_content(model="mockllm/model", content=RUN["parts"]["final_reply"])
        return state

    return solve


def grader(label: str):
    return get_model(
        "openai-api/fakejudge/gpt-4o", base_url=f"{FAKE}/{label}/v1", api_key="sk-local-fake-judge"
    )


def task(label: str, **scorer_args) -> Task:
    return Task(
        dataset=[Sample(input=RUN["parts"]["user"], target=TARGET)],
        solver=replay_run(),
        scorer=model_graded_qa(model=grader(label), **scorer_args),
    )


if __name__ == "__main__":
    import inspect_ai

    print("inspect_ai", inspect_ai.__version__)
    for label, args in (("inspect-default", {}), ("inspect-history", {"include_history": True})):
        logs = eval(task(label, **args), model="mockllm/model", log_dir=LOG_DIR, display="none")
        print(label, logs[0].status, logs[0].results.scores[0].metrics if logs[0].results else None)
