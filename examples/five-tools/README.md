# Does the judge see the tool calls? Five eval tools, one agent run

Written up in the blog post [LLM-as-a-judge for agents: does it see the tool calls?](https://woq.si/blog/llm-as-a-judge-tool-calls/).

We pushed one hand-written support-bot run through the agent-judging features of DeepEval, Inspect, promptfoo, Opik and Arize Phoenix. Each tool's judge was pointed at `judgeproof capture`, which records exactly what the judge received. The findings, tool by tool, are in [`RESULTS.md`](RESULTS.md).

- [`captures/`](captures/): the exact judge requests (`*.request.json`), plus readable copies (`*.prompt.txt`).
- [`run/support_run.json`](run/support_run.json): the agent run.

Check any route yourself:

```bash
judgeproof input check --run run/support_run.json --packet captures/inspect-default/0005-chat_completions.request.json
```

To rerun everything (fresh venvs from lock files, about 2 GB of disk, no network calls to any model):

```bash
./run_all.sh
```
