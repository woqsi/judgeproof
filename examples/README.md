# Examples

| Folder | What it is |
|---|---|
| [`mt-bench/`](mt-bench/) | GPT-4 as a judge vs expert raters on MT-Bench: a reproduction of the published agreement tables, the accuracy trap, labels needed, and position bias. Start with [`RESULTS.md`](mt-bench/RESULTS.md) |
| [`five-tools/`](five-tools/) | What DeepEval, Inspect, promptfoo, Opik and Phoenix actually send to their judge for one agent run. Start with [`RESULTS.md`](five-tools/RESULTS.md) |
| [`real-judge/`](real-judge/) | Does hiding the tool calls change a real judge's grade? 40 runs graded by a real OpenAI judge through Inspect, with and without the tool calls, and with reasoning off and on. Start with [`RESULTS.md`](real-judge/RESULTS.md) |
| [`ci/`](ci/) | A GitHub Actions workflow that runs judgeproof checks on every pull request |

Both experiments were run by Woq, which sells eval services. Each `RESULTS.md` has a conflicts-of-interest note.
