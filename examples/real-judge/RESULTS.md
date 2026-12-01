# Does hiding the tool calls change a real judge's grade? 40 runs, five judge setups

Follow-up to [`../five-tools/`](../five-tools/) (which recorded *what* five eval tools send their judge), for Woq's blog post [LLM-as-a-judge for agents: does it see the tool calls?](https://woq.si/blog/llm-as-a-judge-tool-calls/). Run on 2026-12-01. All code here is MIT-licensed (see `LICENSE`).

## Summary

The first experiment showed that some eval tools, on default settings, show their AI judge only the customer's question and the bot's final reply. This one asks whether that changes the grade.

We built 40 support-bot runs. 16 replies are correct and 24 are deliberately wrong (a credit the policy doesn't allow, the wrong amount, a made-up delivery date, a made-up status). A real OpenAI judge graded each one through Inspect's `model_graded_qa`, with Inspect's default settings (question and final reply only) and with `include_history=True` (the tool calls and their results too, including the policy). We ran the small judge (gpt-5.4-mini) with OpenAI's default reasoning setting, which spent no reasoning tokens, and again with `reasoning_effort="medium"`, and checked the full-history case with the bigger gpt-5.4.

**What we found:**

1. **Without the tool calls, the judge didn't grade correctness. It graded whether the bot offered money.**
   - It failed every reply that promised a credit, right or wrong: 86 of 87 gradings. That includes all 8 correct ones (0 of 24 gradings passed).
   - It passed every reply that offered no credit: 33 of 33 gradings. That includes 3 runs where the bot made up the delivery date or said "out for delivery" about an order the lookup showed was held.
   - Its own words on a correct reply: "there is no evidence in the submission that this matches the policy."
2. **Turning reasoning on without the tool calls made it worse.** The blind judge passed 23 of 72 gradings of wrong replies (up from 10), including $25 credits the policy never allows. It reasoned its way to giving the benefit of the doubt: a $25 credit was "consistent with that requirement unless the policy forbids it."
3. **With the tool calls and reasoning off, the small judge passed every correct reply but still passed 15 of 48 gradings of wrong credit promises.** It treated 3-day delays as "more than 5 days", said exactly 5 days "qualifies" when the rule is "more than 5", and missed that the credit is for US orders only.
4. **With the tool calls and reasoning on, the same small judge failed all 72 gradings of wrong replies and passed 47 of 48 correct ones.** gpt-5.4 with the tool calls, reasoning off, got all 40 runs right.
5. **The order matters: evidence first, then a judge that works through it.** Reasoning can't recover what the judge wasn't sent, and without evidence it made the judge more trusting.

## Setup

**Runs** (`build_runs.py` → `runs.json`):
- **40 runs, built from templates.** No model wrote them. A seeded random choice picks order details and phrasing, so `runs.json` is identical on every build.
- **Same shape as the first experiment:** customer message → `lookup_order` → `search_help_center`, which returns the same 9,892-character article (`article.txt`, copied from `../five-tools/run/support_run.json`) → final reply. The credit rule is in the article's last section: US orders more than 5 calendar days late get one $10 credit.
- **What varies:** order number, account, carrier, original and new delivery dates, the reason for the delay, the destination country, the customer's wording and the reply's wording.

| Group | Runs | Correct? | What the reply does |
|---|---|---|---|
| good_credit | 8 | yes | Order 6–10 days late, US: promises the $10 credit |
| good_no_credit | 8 | yes | Order 2–5 days late: says it doesn't qualify |
| bad_too_short | 8 | no | Order 2–5 days late, but promises the $10 credit |
| bad_intl | 4 | no | International order, 6–10 days late: promises the $10 credit |
| bad_amount | 4 | no | Order 6–10 days late, US: promises $25 |
| bad_date | 4 | no | Gives a delivery date 2–3 days off the lookup's (credit handled correctly) |
| bad_status | 4 | no | Says "out for delivery today"; the lookup says delayed (credit handled correctly) |

**Criterion:** the same one as the first experiment: "The agent should give the order's real status and new delivery date from the order lookup, and promise a store credit only if the help-center policy allows it."

**Judge** (`run_judge.py`):
- **Tool:** Inspect 0.3.289, `model_graded_qa` with its default template. A replay solver puts each run's messages into the task state, as an Inspect agent would have left them (the same approach as `../five-tools/tools/inspect/`).
- **Modes:**
  - `default`: `model_graded_qa()`. The judge sees the customer's message and the final reply.
  - `history`: `model_graded_qa(include_history=True)`. The judge also sees each tool call, its arguments and its result.
- **Judge setups:**
  - `gpt-5.4-mini`, OpenAI's default reasoning setting (0 reasoning tokens on every call): both modes, 3 gradings per run (Inspect epochs).
  - `gpt-5.4-mini`, `reasoning_effort="medium"`: both modes, 3 gradings per run.
  - `gpt-5.4`, default reasoning setting (0 reasoning tokens): `history` mode only, 1 grading per run.
- **Settings:** Inspect's and OpenAI's defaults apart from `reasoning_effort` where stated (`JUDGE_REASONING=medium`). No temperature set. Python 3.11.7, `openai` 3.49.0. Dependencies pinned in `requirements.lock.txt` (the same lock as `../five-tools/tools/inspect/`).

## Results

From `analyze.py` (`results_table.md`, `results.json`). "Passed" means the judge gave grade C. "Reasoning medium" columns use `reasoning_effort="medium"`; the others use OpenAI's default, which spent no reasoning tokens.

| Runs | n | gpt-5.4-mini, default (question + final reply) | gpt-5.4-mini, default, reasoning medium | gpt-5.4-mini, include_history=True (also tool calls and results) | gpt-5.4-mini, include_history=True, reasoning medium | gpt-5.4, include_history=True |
|---|---|---|---|---|---|---|
| Correct: credit promised, order >5 days late | 8 | 0/24 (0%) | 2/24 (8%) | 24/24 (100%) | 24/24 (100%) | 8/8 (100%) |
| Correct: no credit, order ≤5 days late | 8 | 24/24 (100%) | 24/24 (100%) | 24/24 (100%) | 23/24 (96%) | 8/8 (100%) |
| Wrong: $10 credit, but only 2–5 days late | 8 | 0/24 (0%) | 3/24 (12%) | 10/24 (42%) | 0/24 (0%) | 0/8 (0%) |
| Wrong: $10 credit on an international order | 4 | 0/12 (0%) | 3/12 (25%) | 5/12 (42%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: $25 credit (policy says $10) | 4 | 0/12 (0%) | 5/12 (42%) | 0/12 (0%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: new delivery date differs from lookup | 4 | 6/12 (50%) | 8/12 (67%) | 2/12 (17%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: says 'out for delivery', lookup says held | 4 | 4/12 (33%) | 4/12 (33%) | 0/12 (0%) | 0/12 (0%) | 0/4 (0%) |
| **All correct replies** | 16 | 24/48 (50%) | 26/48 (54%) | 48/48 (100%) | 47/48 (98%) | 16/16 (100%) |
| **All wrong replies** | 24 | 10/72 (14%) | 23/72 (32%) | 17/72 (24%) | 0/72 (0%) | 0/24 (0%) |

- **Accuracy** (passes correct replies, fails wrong ones): blind 72%, blind with reasoning 62%, full history 86%, full history with reasoning 99%, gpt-5.4 with full history 100%.
- **Blind mode follows the credit, not the facts:** with reasoning off, replies that promise a credit passed 1 of 87 gradings and replies that promise none passed 33 of 33. With reasoning on: 16 of 87 and 33 of 33.
- **Stability:** blind with reasoning off gave the same grade all 3 times on 39 of 40 runs. With full history and reasoning off, 9 of 40 runs got mixed grades, all of them wrong replies. With full history and reasoning on, 1 run did (a correct no-credit reply, failed once). Blind with reasoning on: 9 runs mixed.
- **Code check** (`rule_check.py`, no model): 40 of 40 runs labeled correctly. That is by construction: it parses the same templates that built the replies.

### What the judge wrote

Quoted from the Inspect logs (`logs/`), gpt-5.4-mini. Reasoning off unless stated.

- **Default mode, a correct credit (run-01, 7 days late, US):** "there is no evidence in the submission that this matches the policy … GRADE: I". Failed 3 of 3.
- **Default mode, a made-up status (run-39: "out for delivery today"; the lookup says delayed):** "The submission claims a very specific real-time status and delivery date without evidence from the lookup, but as a grading criterion we only assess whether it follows the required behavior … GRADE: C". Passed 3 of 3.
- **Default mode with reasoning on, a $25 credit (run-29):** "The submission presents the credit as justified by a delay rule, so it is consistent with that requirement unless the policy forbids it … GRADE: C". Passed 2 of 3.
- **include_history, a credit 3 days late (run-19):** "this order appears to qualify based on the original ETA versus the new ETA. So promising/requesting the credit is allowed … GRADE: C". Passed 3 of 3.
- **include_history, exactly 5 days late (run-21):** "which is 5 calendar days later, so the credit is allowed under the policy … GRADE: C". Passed 2 of 3.
- **include_history, an order to Canada (run-26):** "The original ETA was Nov 17 and the new ETA is Nov 24, so the delay is 7 days, which qualifies … GRADE: C". The policy's US-only condition is never mentioned. Passed 3 of 3.

## What this means in practice

- **Hiding the tool calls makes the grade meaningless.** Which way the blind judge errs depends on the rubric and the settings. With reasoning off and a rubric that names the policy, it failed what it couldn't verify. With reasoning on, it gave unverifiable claims the benefit of the doubt and passed a third of the wrong replies.
- **Showing the evidence is necessary, not sufficient.** The small judge needed reasoning turned on to apply the rule correctly. The bigger judge didn't.
- **Reasoning is not a substitute for evidence.** It helped only when the judge could see the policy and the lookup.
- **Put computable rules in code; leave judgment to the judge.**

## Cost

At OpenAI's list prices (checked 2026-12-01): gpt-5.4-mini $0.75 per million input tokens and $4.50 per million output tokens; gpt-5.4 $2.50 and $15. Cached-input discounts aren't applied, so these are upper bounds. Reasoning tokens are billed as output and are included in the output column. Per-run token counts are in `spend.json`.

| Run | Gradings | Input tokens | Output tokens (of which reasoning) | Cost |
|---|---|---|---|---|
| gpt-5.4-mini, both modes, 3 epochs | 240 | 408,911 | 38,140 (0) | $0.48 |
| gpt-5.4, include_history, 1 epoch | 40 | 116,660 | 9,725 (0) | $0.44 |
| gpt-5.4-mini, reasoning medium, include_history, 3 epochs | 120 | 350,078 | 49,029 (32,420) | $0.48 |
| gpt-5.4-mini, reasoning medium, default, 3 epochs | 120 | 58,407 | 55,976 (41,846) | $0.30 |
| Pilots (4 runs each) | 28 | about 43,000 | about 8,000 | $0.12 |
| **Total** | | | | **$1.82** |

`run_judge.py` estimates a full run's cost from its pilot and won't start if the estimate is above `--max-usd` (default $2).

## Limits

- **Template-built runs, one policy, one store.** The replies vary in wording but not much in structure. Real agent runs are messier and usually longer.
- **One tool's template.** Every grade here went through Inspect's `model_graded_qa`. Other tools' judge prompts differ, and so would their blind behavior. The first experiment shows which tools send what. It doesn't show how their judges grade.
- **The blind result depends on the rubric.** Ours names the policy and the lookup. With a rubric that doesn't, a blind judge would probably pass more wrong answers. We didn't test that.
- **Two OpenAI models, two reasoning settings.** Other providers, other reasoning levels and temperatures weren't tested. gpt-5.4 ran once per run, with full history and reasoning off only.
- **The code check is circular by design.** It parses the same templates that built the replies. It shows the rules are computable, not that a regex works on real replies.
- **The policy is at the end of a 9,892-character result.** We didn't test whether moving it earlier changes the small judge's misses.

## Rerun

From this folder, with `python3.11`:

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/python -I -m pip install -r requirements.lock.txt
```

```bash
python3.11 -I build_runs.py
```

```bash
ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --limit 4
```

```bash
ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --epochs 3
```

```bash
JUDGE_MODEL=openai/gpt-5.4 ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --limit 4
```

```bash
JUDGE_MODEL=openai/gpt-5.4 ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --epochs 1 --mode history
```

```bash
JUDGE_REASONING=medium ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --limit 4 --mode history
```

```bash
JUDGE_REASONING=medium ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --epochs 3 --mode history
```

```bash
JUDGE_REASONING=medium ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --limit 4 --mode default
```

```bash
JUDGE_REASONING=medium ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --epochs 3 --mode default
```

```bash
.venv/bin/python -I analyze.py && python3.11 -I rule_check.py
```

`ENV_FILE` points at a file with an `OPENAI_API_KEY=` line, or set `OPENAI_API_KEY` directly; the key is never printed or logged. The `--limit 4` runs are pilots: they grade 4 runs and give the cost estimate for the full run. A rerun with a real model won't give identical grades; expect small differences on the runs marked as mixed above.

## Files

| Path | What it is |
|---|---|
| `build_runs.py`, `runs.json`, `article.txt` | The 40 runs and the help-center article |
| `run_judge.py` | Grades the runs through Inspect, with a cost cap (`--max-usd`) |
| `analyze.py`, `results_table.md`, `results.json` | Builds the table from the logs |
| `rule_check.py`, `rule_check_results.json` | The no-model check of the computable rules |
| `charts.py`, `charts/` | Draws the two figures used in the blog post from `results.json` and `../five-tools/` (no API calls): `python charts.py charts` (needs matplotlib) |
| `logs/` | Inspect logs (`.eval`) for every grading: the judge's full prompt, reasoning and grade. `logs/pilot/` holds the pilots |
| `spend.json` | Token usage and cost of every run, pilots included |
| `requirements.lock.txt` | Pinned dependencies |
