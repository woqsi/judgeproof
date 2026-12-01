# Does hiding the tool calls change a real judge's grade?

Written up in the blog post [LLM-as-a-judge for agents: does it see the tool calls?](https://woq.si/blog/llm-as-a-judge-tool-calls/).

[`../five-tools/`](../five-tools/) recorded *what* five eval tools send their judge. This experiment asks whether it matters. We built 40 support-bot runs: 16 correct replies and 24 deliberately wrong ones. A real OpenAI judge graded every run through Inspect's `model_graded_qa`, both on default settings (question and final reply only) and with `include_history=True` (tool calls and results too). The small judge (gpt-5.4-mini) ran with reasoning off and with `reasoning_effort="medium"`; gpt-5.4 checked the full-history case.

The findings, the judge's own words, the cost ($1.82 at OpenAI's list prices) and the limits are in [`RESULTS.md`](RESULTS.md). The per-category table is in [`results_table.md`](results_table.md).

What's here:
- `build_runs.py` → `runs.json`: the 40 runs, built from templates around `article.txt`.
- `run_judge.py`: grades the runs through Inspect, with a cost cap (`--max-usd`).
- `logs/`: the Inspect logs of every grading.
- `analyze.py` → `results.json`, `results_table.md`.
- `rule_check.py`: the same rules checked in plain code, with no judge.
- `charts.py` → `charts/`: the two figures from the blog post, drawn from the results.

To rerun the analysis from the saved logs (no API key needed):

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/python -I -m pip install -r requirements.lock.txt
```

```bash
.venv/bin/python -I analyze.py
```

Re-grading needs an OpenAI API key, either in `OPENAI_API_KEY` or in a file named by `ENV_FILE`. See "Rerun" in `RESULTS.md`.
