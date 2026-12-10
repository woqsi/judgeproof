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
"""Opik: grade the hand-written run with Opik's two agent judges that run locally.

  opik-task-completion  AgentTaskCompletionJudge.score(output=...): takes one
                        string that YOU build. We pass the whole run as JSON, the
                        most complete thing a user could pass, to check that Opik
                        delivers it intact.
  opik-trajectory       TrajectoryAccuracy.score(goal, trajectory, final_result):
                        Opik formats the thought/action/observation steps you give it.

Not covered here: Opik's trace-reading judge (LLMJudge in "agentic" mode), which
runs inside server-backed test suites; it needs the Opik server.

Each judge uses Opik's default LiteLLM model name with only the base URL
changed to the local fake judge. Tracking is off: nothing is sent to an Opik server.
"""
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
# FIVE_TOOLS_RUN: another run file to replay, e.g. a canary run (judgeproof input canary)
RUN = json.loads(pathlib.Path(os.environ.get("FIVE_TOOLS_RUN") or HERE.parent.parent / "run" / "support_run.json")
                 .read_text())
PARTS = RUN["parts"]
FAKE = os.environ.get("FAKE_JUDGE_URL", "http://127.0.0.1:8765")

from opik.evaluation.metrics import AgentTaskCompletionJudge, TrajectoryAccuracy  # noqa: E402
from opik.evaluation.models import LiteLLMChatModel  # noqa: E402


def judge(label: str) -> LiteLLMChatModel:
    return LiteLLMChatModel(
        model_name="gpt-5-nano",  # Opik's default judge model name
        track=False,
        api_base=f"{FAKE}/{label}/v1",
        api_key="sk-local-fake-judge",
    )


def call_text(call) -> str:
    args = ", ".join(f"{k}={json.dumps(v)}" for k, v in call["arguments"].items())
    return f"{call['name']}({args})"


def run_task_completion():
    transcript = json.dumps({"messages": RUN["messages"]}, indent=2, ensure_ascii=False)
    metric = AgentTaskCompletionJudge(model=judge("opik-task-completion"), track=False)
    return metric.score(output=transcript)


def run_trajectory():
    trajectory = [
        {
            "thought": call["text_before"] or "",
            "action": call_text(call),
            "observation": call["result"],
        }
        for call in PARTS["calls"]
    ]
    metric = TrajectoryAccuracy(model=judge("opik-trajectory"), track=False)
    return metric.score(goal=PARTS["user"], trajectory=trajectory, final_result=PARTS["final_reply"])


if __name__ == "__main__":
    import opik

    print("opik", opik.__version__)
    for name, fn in (("task-completion", run_task_completion), ("trajectory", run_trajectory)):
        try:
            result = fn()
            print(name, "score:", result.value)
        except Exception as exc:  # the captured prompt is what matters; report parse errors
            print(name, "raised", type(exc).__name__, str(exc)[:300])
