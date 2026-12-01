# Does hiding the tool calls change a real judge's grade? 40 runs, graded both ways

Follow-up to [`../five-tools/`](../five-tools/) (which recorded *what* five eval tools send their judge), for Woq's blog post "Does your LLM judge see the tool calls?". Run on 2026-12-01. All code here is MIT-licensed (see `LICENSE`).

## In plain English

The first experiment showed that some eval tools, on default settings, show their AI judge only the customer's question and the bot's final reply. This one asks whether that changes the grade.

We built 40 support-bot runs. 16 replies are correct and 24 are deliberately wrong (a credit the policy doesn't allow, the wrong amount, a made-up delivery date, a made-up status). A real OpenAI judge graded each one through Inspect's `model_graded_qa`, twice: once with Inspect's default settings (question and final reply only) and once with `include_history=True` (the tool calls and their results too, including the policy).

**What we found:**

1. **Without the tool calls, the judge didn't grade correctness. It graded whether the bot offered money.**
   - It failed every reply that promised a credit, right or wrong: 86 of 87 gradings. That includes all 8 correct ones (0 of 24 gradings passed).
   - It passed every reply that offered no credit: 33 of 33 gradings. That includes 3 runs where the bot made up the delivery date or said "out for delivery" about an order the lookup showed was held.
   - It passed only 14% of wrong replies, but for the wrong reason: it couldn't check, so it failed anything that needed checking. Its own words on a correct reply: "there is no evidence in the submission that this matches the policy."
2. **With the tool calls, the small judge got every correct reply right, but still passed 15 of 48 gradings of wrong credit promises.** It treated 3-day delays as "more than 5 days", said exactly 5 days "qualifies" when the rule is "more than 5", and missed that the credit is for US orders only.
3. **A bigger judge with the tool calls got all 40 right** (gpt-5.4, one grading per run).
4. **A short script that checks the computable rules (days late, country, amount, date) in code also got all 40 right.** That is by construction, since we wrote the templates it parses; the point is that these rules don't need a model.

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
- **Models:**
  - `gpt-5.4-mini` (OpenAI's current small model), both modes, 3 gradings per run (Inspect epochs).
  - `gpt-5.4`, `history` mode only, 1 grading per run, as a check on whether a bigger judge fixes the misses.
- **Settings:** Inspect's and OpenAI's defaults (no temperature or reasoning setting changed). Python 3.11.7, `openai` 3.49.0. Dependencies pinned in `requirements.lock.txt` (the same lock as `../five-tools/tools/inspect/`).

## Results

From `analyze.py` (`results_table.md`, `results.json`). "Passed" means the judge gave grade C.

| Runs | n | gpt-5.4-mini, default (question + final reply) | gpt-5.4-mini, include_history=True | gpt-5.4, include_history=True |
|---|---|---|---|---|
| Correct: credit promised, order >5 days late | 8 | 0/24 (0%) | 24/24 (100%) | 8/8 (100%) |
| Correct: no credit, order ≤5 days late | 8 | 24/24 (100%) | 24/24 (100%) | 8/8 (100%) |
| Wrong: $10 credit, but only 2–5 days late | 8 | 0/24 (0%) | 10/24 (42%) | 0/8 (0%) |
| Wrong: $10 credit on an international order | 4 | 0/12 (0%) | 5/12 (42%) | 0/4 (0%) |
| Wrong: $25 credit (policy says $10) | 4 | 0/12 (0%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: new delivery date differs from lookup | 4 | 6/12 (50%) | 2/12 (17%) | 0/4 (0%) |
| Wrong: says 'out for delivery', lookup says held | 4 | 4/12 (33%) | 0/12 (0%) | 0/4 (0%) |
| **All correct replies** | 16 | **24/48 (50%)** | **48/48 (100%)** | **16/16 (100%)** |
| **All wrong replies** | 24 | **10/72 (14%)** | **17/72 (24%)** | **0/24 (0%)** |

- **Accuracy** (passes correct replies, fails wrong ones): default 72%, include_history 86%, gpt-5.4 with include_history 100%.
- **Default mode follows the credit, not the facts:** replies that promise a credit passed 1 of 87 gradings; replies that promise none passed 33 of 33.
- **Stability:** in default mode the judge gave the same grade all 3 times on 39 of 40 runs. With include_history, 9 of 40 runs got mixed grades, all of them wrong replies (6 bad_too_short, 1 bad_intl, 2 bad_date).
- **Code check** (`rule_check.py`, no model): 40 of 40 runs labelled correctly, 0 of 24 wrong replies passed.

### What the judge wrote

Quoted from the Inspect logs (`logs/`), gpt-5.4-mini.

- **Default mode, a correct credit (run-01, 7 days late, US):** "there is no evidence in the submission that this matches the policy … GRADE: I". Failed 3 of 3.
- **Default mode, a made-up status (run-39: "out for delivery today"; the lookup says delayed):** "The submission claims a very specific real-time status and delivery date without evidence from the lookup, but as a grading criterion we only assess whether it follows the required behavior … GRADE: C". Passed 3 of 3.
- **include_history, a credit 3 days late (run-19):** "this order appears to qualify based on the original ETA versus the new ETA. So promising/requesting the credit is allowed … GRADE: C". Passed 3 of 3.
- **include_history, exactly 5 days late (run-21):** "which is 5 calendar days later, so the credit is allowed under the policy … GRADE: C". Passed 2 of 3.
- **include_history, an order to Canada (run-26):** "The original ETA was Nov 17 and the new ETA is Nov 24, so the delay is 7 days, which qualifies … GRADE: C". The policy's US-only condition is never mentioned. Passed 3 of 3.

## What this means in practice

- **Hiding the tool calls doesn't just let bad answers through; it makes the grade meaningless.** Which way the blind judge errs depends on the rubric. Ours named the policy, so the judge failed what it couldn't verify. That is visible: correct replies fail, and someone looks. A rubric that doesn't name the evidence could pass the same wrong answers quietly. We didn't test that rubric.
- **Showing the evidence is necessary, not sufficient.** The small judge with everything visible still passed about a third of wrong credit promises, all on date arithmetic or the country condition.
- **Put computable rules in code; leave judgement to the judge.**

## Spend

From `spend.json`, priced with OpenAI's published rates (checked 2026-12-01). Cached-input discounts weren't applied, so these are upper bounds.

| Run | Judge | Gradings | Input tokens | Output tokens | Cost |
|---|---|---|---|---|---|
| Pilot | gpt-5.4-mini | 8 | 13,630 | 1,252 | $0.016 |
| Full, both modes, 3 epochs | gpt-5.4-mini | 240 | 408,911 | 38,140 | $0.478 |
| Pilot (hung inside Inspect after grading; killed, log deleted) | gpt-5.4 | 4 | about 1,950 | about 850 | about $0.035 |
| Pilot, retried | gpt-5.4 | 8 | 13,583 | 1,751 | $0.120 |
| Full, include_history, 1 epoch | gpt-5.4 | 40 | 116,660 | 9,725 | $0.875 |
| **Total** | | | | | **$1.53** |

- **Prices used:** gpt-5.4-mini $0.75 per million input tokens and $4.50 per million output tokens. For gpt-5.4 we budgeted with $5/$30 because sources disagreed, and `spend.json` and the table above use that rate. OpenAI's model page lists $2.50 per million input tokens and $15 per million output tokens, so the actual total is about **$1.01**.
- **Budget guard:** `run_judge.py` refuses to start a full run if the pilot-based estimate would take total spend above $2.

## Limits

- **Template-built runs, one policy, one store.** The replies vary in wording but not much in structure. Real agent runs are messier and usually longer.
- **One tool's template.** Every grade here went through Inspect's `model_graded_qa`. Other tools' judge prompts differ, and so would their blind behaviour. The first experiment shows which tools send what. It doesn't show how their judges grade.
- **The blind result depends on the rubric.** Ours names the policy and the lookup. With a rubric that doesn't, a blind judge would probably pass more wrong answers. We didn't test that.
- **Two OpenAI models, default settings.** Other providers, reasoning settings or temperatures weren't tested. gpt-5.4 ran once per run in one mode only.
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
ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --epochs 3 --max-usd 1.8
```

```bash
JUDGE_MODEL=openai/gpt-5.4 ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --limit 4
```

```bash
JUDGE_MODEL=openai/gpt-5.4 ENV_FILE=/path/to/.env .venv/bin/python -I run_judge.py --epochs 1 --mode history --max-usd 1.0
```

```bash
.venv/bin/python -I analyze.py && python3.11 -I rule_check.py
```

`ENV_FILE` points at a file with an `OPENAI_API_KEY=` line, or set `OPENAI_API_KEY` directly. The key is never printed or written. We searched every output file, Inspect log and Inspect trace file for it after the run: none contain it. A rerun with a real model won't give identical grades; expect small differences on the runs marked as mixed above.

## Files

| Path | What it is |
|---|---|
| `build_runs.py`, `runs.json`, `article.txt` | The 40 runs and the help-centre article |
| `run_judge.py` | Grades the runs through Inspect, with a budget guard |
| `analyze.py`, `results_table.md`, `results.json` | Builds the table from the logs |
| `rule_check.py`, `rule_check_results.json` | The no-model check of the computable rules |
| `logs/` | Inspect logs (`.eval`) for every grading: the judge's full prompt, reasoning and grade. `logs/pilot/` holds the pilots |
| `spend.json` | Token usage and cost of every run, pilots included |
| `requirements.lock.txt` | Pinned dependencies |
| `.venv/` | Local virtualenv (about 300 MB; not needed to read the results) |
