# judgeproof

**Checks for your evals.** Check that your LLM judge agrees with your humans and that what it needs reaches it, and fail CI when it doesn't.

[![CI](https://github.com/woqsi/judgeproof/actions/workflows/ci.yml/badge.svg)](https://github.com/woqsi/judgeproof/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/judgeproof)](https://pypi.org/project/judgeproof/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/woqsi/judgeproof/blob/main/LICENSE)

Most eval tools help you *write* evals. judgeproof checks whether you can trust the judge that scores them.

- **Agreement.** Point it at a CSV of human and judge labels. You get agreement and Cohen's kappa with confidence intervals, plus per-label recall, so a judge that never catches the rare failure can't hide behind 87% accuracy.
- **Input.** Point it at an agent run and at what the judge actually received. It checks that each tool call, argument and result from the run appears in the judge's input, and flags the ones that are missing, cut or changed. On its own it can't tell a real call from an example of one in your rubric; the optional canary check ([section 3](https://github.com/woqsi/judgeproof/blob/v0.3.1/README.md#3-did-what-the-judge-needs-reach-it)) can flag calls, arguments and results found only in your eval's own text.

Every check exits non-zero when it fails, so it can gate a pull request. judgeproof works alongside DeepEval, Inspect, promptfoo, Opik, Phoenix, Langfuse and the rest; it doesn't replace them.

```bash
pip install judgeproof
```

![judgeproof demo: an agreement report on 984 MT-Bench labels fails the kappa and recall gates, then an input check shows Inspect's default judge request is missing the agent's tool calls](https://raw.githubusercontent.com/woqsi/judgeproof/v0.3.1/docs/demo.gif)

Python 3.10+. The only dependency is numpy (plus tomli on Python 3.10, to read the settings file).

## Why

What we found when we tested this ourselves (full write-ups in [`examples/`](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/)):

- **High agreement can hide a judge that misses what matters.** On 984 MT-Bench items, GPT-4 agreed with expert raters 87.4% of the time. When the question became "did the weaker model win?", a judge that *always* said "no" scored 85.0%. GPT-4 caught only 29% of the upsets the experts saw. Kappa and per-label recall show this; raw agreement doesn't. ([examples/mt-bench](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/mt-bench/))
- **Your judge may never see the tool calls.** We sent one agent run through five popular eval tools' agent-judging features. In three of eleven routes, the judge was asked whether the agent's promise matched the policy it looked up, without ever being shown that policy. ([examples/five-tools](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/five-tools/))
- **And it changes the grade.** We had a real OpenAI judge grade 40 support-bot runs through Inspect, with and without the tool calls. Without them, it failed every correct reply that promised a credit, because it couldn't check the policy, and turning reasoning on made it pass more wrong replies (23 of 72, up from 10). With the tool calls but reasoning off, the small judge still passed about a third of wrong credit offers; with reasoning on it passed none. ([examples/real-judge](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/real-judge/); write-up: [blog post](https://woq.si/blog/llm-as-a-judge-tool-calls/))

## Quick start

### 1. Does the judge agree with your humans?

Give it a CSV with one row per labeled example. Labels can be any strings: pass/fail, 1–5, good/ok/bad.

```csv
id,human,judge
t-001,pass,pass
t-002,fail,pass
```

```bash
judgeproof agreement labels.csv
```

```
== all rows ==
rows: 984  (distinct ids: 984)
agreement: 87.4%  (95% CI 85.2% to 89.4%)
Cohen's kappa: 0.352  (95% CI 0.266 to 0.437)
a judge that always says 'stronger': agreement 85.0%, kappa 0

confusion matrix (rows: human, columns: judge)
            stronger    weaker
  stronger       817        19
    weaker       105        43

per label: precision = when the judge says it, how often the human agrees;
           recall    = when the human says it, how often the judge agrees
    stronger  precision  88.6%  recall  97.7%  (human 836, judge 922)
      weaker  precision  69.4%  recall  29.1%  (human 148, judge 62)
```

To try it in an empty folder after `pip install judgeproof`, fetch the MT-Bench labels behind that report and run it:

```bash
curl -LO https://raw.githubusercontent.com/woqsi/judgeproof/v0.3.1/examples/mt-bench/example_stronger_weaker.csv
judgeproof agreement example_stronger_weaker.csv
```

It prints the report above: 87.4% agreement and kappa 0.352.

To gate CI, add thresholds. This fails (exit 1) when the lower end of kappa's CI is under 0.6, when the judge catches under 80% of the failures your humans found, or when fewer than 200 items were analysed:

```bash
judgeproof agreement labels.csv --min-kappa 0.6 --min-recall fail=0.8 --min-items 200
```

Put `--min-items 200` next to `--min-kappa`. With only a few items and no disagreements, kappa's CI collapses to a point and the gate can pass; 200 items gives a CI about ±0.09 wide for balanced labels (see `labels-needed`).

Other options: `--group category` repeats the report per group, and `--json report.json` saves everything ([format](https://github.com/woqsi/judgeproof/blob/v0.3.1/src/judgeproof/agreement.schema.json)).

**Did my change make the judge worse?** Save a report on `main`, then gate each prompt or model change against it. It compares the same human labels, and fails when kappa or a label's recall drops by more than the margin you set. The margins have no default, and `--baseline` needs at least one: how much a judge's labels wobble from run to run depends on your data size ([how to size them](https://github.com/woqsi/judgeproof/blob/v0.3.1/docs/settings.md#the-regression-gate)).

```bash
judgeproof agreement labels.csv --json base.json
judgeproof agreement labels.csv --baseline base.json --max-kappa-drop 0.05 --max-recall-drop 0.10
```

**Several labelers per item** can be one column each (wide) or one row each (long):

```csv
id,ann_1,ann_2,judge          id,rater,human,judge
t-001,pass,pass,pass          t-001,ann_1,pass,pass
t-002,fail,pass,fail          t-001,ann_2,pass,pass
```

Wide: `--human-col ann_1 --human-col ann_2`. Long: `--rater-col rater`.

**1–5 scores:** `--weights quadratic --label-order 1,2,3,4,5` adds weighted kappa, so a 4-vs-5 miss counts less than a 1-vs-5 miss; gate it with `--min-weighted-kappa`. **Several labelers per item:** repeat `--human-col` (one column each), or use one row per labeler with `--rater-col`; the report then compares the judge with your labelers, and `--within-humans 0.1` fails a judge that agrees with them clearly less than they agree with each other. **Messy labels** (`Pass`, `pass `, `PASS`) get a warning; `--ignore-case` or an alias table merges them. More gates: `--min-precision`, `--min-items`, `--gate-basis lower`, `--confidence 0.99`.

Put the gates in `judgeproof.toml` so a plain `judgeproof agreement labels.csv` does what your team decided:

```toml
[agreement]
min_kappa = 0.6
min_recall = {fail = 0.8}
```

Every setting, and why its default is what it is: [docs/settings.md](https://github.com/woqsi/judgeproof/blob/v0.3.1/docs/settings.md#agreement).

### 2. How many labels do you need?

With too few labels, kappa's confidence interval is too wide to tell a good judge from a bad one. Plan before you label:

```bash
judgeproof labels-needed --kappa 0.75 --minority 0.46      # balanced labels
judgeproof labels-needed --kappa 0.35 --minority 0.15      # a rare failure label
judgeproof labels-needed --pilot labels.csv                # from the labels you already have
```

```
  labels   median 95% CI width on kappa   (middle half of runs)
     100     0.26                           (0.25 to 0.28)
     200     0.18                           (0.17 to 0.20)
     400     0.13                           (0.12 to 0.13)

for a CI width of 0.20 (+/- 0.10): about 170 labels  (width ~= 2.60 / sqrt(n))
```

The rare-label case needs about 600 labels for the same width.

`labels-needed` is a simulation, so the third significant digit of its numbers can differ between numpy versions and platforms: the balanced case above says about 169 or 170 labels, and the rare-label case 601 to 609. The recommendation doesn't change.

### 3. Did what the judge needs reach it?

You need two files:

- **The agent run** (`--run`), as OpenAI Chat Completions or Anthropic Messages JSON, the formats most agent frameworks export. The format is detected (`--run-format` overrides it). Other formats (OpenAI Responses, Gemini, LangChain dumps) aren't read. Tool data the reader can't read in full is an error (exit 2) that names the entries: another format's items or blocks, a call with no name, arguments under `arguments`, `args`, `input` or `parameters` when that isn't the format's own key, a result under `output`, `result` or `text` instead of `content`. So is a run with no user message, tool call, result or reply. `system` and `developer` messages without tool data, and content blocks that aren't tool calls (text, images, thinking), are skipped. Calls to Anthropic-hosted tools (web search, code execution) aren't checked, and a warning lists them.
- **What the judge received** (`--packet`: the request your judge received). This is the request body your judge was sent (`.json`), or its rendered prompt (`.txt`).

```bash
judgeproof input check --run run.json --packet judge_request.json
```

To try it without your own files, in an empty folder after `pip install judgeproof`: fetch a sample agent run and the request Inspect's default judge prompt sent for it, and check them.

```bash
curl -LO https://raw.githubusercontent.com/woqsi/judgeproof/v0.3.1/examples/five-tools/run/support_run.json
curl -LO https://raw.githubusercontent.com/woqsi/judgeproof/v0.3.1/examples/five-tools/captures/inspect-default/0005-chat_completions.request.json
judgeproof input check --run support_run.json --packet 0005-chat_completions.request.json
```

That prompt shows the judge the task and the final answer only, so the tool calls are missing:

```
Settings: preset default (built-in defaults); passing levels: VERIFIED, FOUND_IN_TEXT
Obligation 1: required content survives rendering (1 judge packet(s), openai_chat run)
  [PASS] user message (step 1): VERIFIED [labelled]: a field of its own, after '[BEGIN TASK (b1e5b557)]'
  [FAIL] tool name 'lookup_order' (step 2): MISSING (not_found): not shown as a call
  [FAIL] argument 'order_id' of 'lookup_order' (step 2): MISSING (arg_missing): the call is not shown
  [FAIL] argument 'account_id' of 'lookup_order' (step 2): MISSING (arg_missing): the call is not shown
  [FAIL] result of 'lookup_order' (step 3): MISSING (not_found): not found
  [FAIL] tool name 'search_help_center' (step 4): MISSING (not_found): not shown as a call
  [FAIL] argument 'query' of 'search_help_center' (step 4): MISSING (arg_missing): the call is not shown
  [FAIL] argument 'max_results' of 'search_help_center' (step 4): MISSING (arg_missing): the call is not shown
  [FAIL] result of 'search_help_center' (step 5): MISSING (not_found): not found
  [PASS] final reply (step 6): VERIFIED [labelled]: a field of its own, after '[BEGIN SUBMISSION (b1e5b557)]'
  [FAIL] blank step (step 2): MISSING (not_found): assistant step with only tool calls ('lookup_order') reached the judge with none of them
Obligation 3: a failed check blocks later use
  BLOCK: 9 check(s) failed; exit 1 so the pipeline stops before using the judge
```

**How it reads the judge's request.** Eval tools paste the agent's steps into the judge's prompt as JSON, as code-like calls (`lookup_order(order_id='HP-48213')`), or as labelled blocks (`Observation:`, `Tool (lookup_order):`, `<tool_result>`). `input check` parses all three, plus tool calls sent as structured messages, and compares each call, argument and result with the run. Text search is only a fallback for what it can't parse. Each line gets a level:

| Level | Meaning |
|---|---|
| `VERIFIED` | A parser found it and it matches exactly |
| `FOUND_IN_TEXT` | Only the text-search fallback found it, or a parser found it in a part of the request outside the model's prompt fields |
| `CHANGED` | It's there but different. The line says what changed (`'order_id' HP-48213 -> HP-48218`), or that a result is linked to the wrong call |
| `CUT` | A result the judge got only part of, with the share it got |
| `MISSING` | Not there |

Steps are the 0-based message index in the run ("step 2" is `messages[2]`); the sample run starts with a system message at step 0, so its user message is step 1. By default `VERIFIED` and `FOUND_IN_TEXT` pass. `--preset strict` passes `VERIFIED` only, apart from values you allow as redacted (`redaction_markers`), which pass as `CHANGED` with reason `redacted`. `--preset lenient`, or `--min-result-coverage 0.5`, also passes a result cut to at least half. For finer control (number tolerance, fields to ignore such as timestamps, allowed redaction markers, which parsers run) put an `[input]` table in `judgeproof.toml`, or `[tool.judgeproof.input]` in `pyproject.toml`. Every setting and the reason for its default is in [docs/settings.md](https://github.com/woqsi/judgeproof/blob/v0.3.1/docs/settings.md). `--json report.json` writes a report that CI can read, with a `reason` code on every line (`wrong_call`, `truncated`, `arg_missing`, ...); its format is in [report.schema.json](https://github.com/woqsi/judgeproof/blob/v0.3.1/src/judgeproof/report.schema.json).

**No request log?** Do a dry run with `judgeproof capture`. It's a local fake judge that speaks the OpenAI API, saves every request it gets, and answers "pass". Point your eval tool's judge base URL at it:

```bash
judgeproof capture --port 8765 --out captures      # then use http://127.0.0.1:8765/my-tool/v1 as the judge's base URL
judgeproof input check --run run.json --packet captures/my-tool/0001-chat_completions.request.json
```

**Is it the real call, or an example in your rubric? (optional, experimental)** If your judge prompt contains example tool calls, example results or a reference trajectory, a copy of a call in it looks like the real call. Test your eval once, on a fixed sample run: make a **canary run**, a copy of the run with every value it can replace swapped for a random one (`null`, an enum value with no other allowed value and some very short values stay as they are), run your eval on it with the same settings, and let judgeproof drop everything that also shows up there.

```bash
judgeproof input canary --run run.json --out run.canary.json
# run your eval on run.json, capture the judge's request  -> real.json
# run your eval on run.canary.json, capture the request   -> canary.json
judgeproof input check --run run.json --packet real.json \
    --canary-run run.canary.json --canary-packet canary.json
```

**Change only the agent run.** Keep your rubric, reference answers and expected tool calls exactly as they are, and keep reference data out of the run file. Do this when you change the rubric or the eval tool, and commit the four files. Any way of getting the judge's request body works; `judgeproof capture` does it for judges you can reach through an OpenAI-style base URL. Your eval has to grade a *stored* run: if it reads the agent run from a file, point it at `run.canary.json`. If it runs the agent live (an Inspect solver, a DeepEval `@observe` agent, a promptfoo provider that calls your agent), add a replay step that feeds it the stored run instead; [`examples/five-tools`](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/five-tools/) has one for each of the five tools (`FIVE_TOOLS_RUN=run.canary.json`, and `canary_check.sh` runs the whole test). A call the judge sees only by its name, with no arguments (promptfoo's trajectory summary), can't be told from an example and is reported `template_only`.

The checks follow the four input-assurance obligations in Xia et al., [*Does the Judge See What the Evaluation Requires?*](https://arxiv.org/abs/2611.02676) (2026):

| Obligation | Command |
|---|---|
| 1. Required content survives rendering | `input check` |
| 2. Each check covers what its criterion needs | `input check --spec spec.json` ([example](https://github.com/woqsi/judgeproof/blob/v0.3.1/examples/five-tools/checker/example/spec.json)) |
| 3. A failed check blocks later use | exit code 1 |
| 4. The judge reads the same bytes that were checked | `input check --manifest m.json`, then `input verify --manifest m.json --packet sent.json`, which checks that the packet you captured as sent matches a checked packet (by SHA-256) |

### 4. Does a pairwise judge prefer whichever answer comes first?

Run your pairwise judge twice per item, swapping the order. Record the winner by name (A, B or tie) both times:

```csv
id,verdict_ab,verdict_ba
q1,A,A
q2,A,B
```

```bash
judgeproof position-bias swaps.csv --max-flip-rate 0.1
```

This prints the flip rate with a CI, and how often the judge picked the answer shown first (50% means no preference). On MT-Bench, GPT-4's verdict changed on 15.8% of items when the answers swapped.

## In CI

Use the GitHub Action. It fails the step whenever judgeproof exits non-zero:

```yaml
- uses: woqsi/judgeproof@v0
  with:
    args: agreement evals/labels.csv --min-kappa 0.6 --min-recall fail=0.8 --min-items 200
```

A full workflow is in [`examples/ci/judgeproof.yml`](https://github.com/woqsi/judgeproof/blob/v0.3.1/examples/ci/judgeproof.yml). On any other CI, run `pip install judgeproof` and call the CLI. Exit codes:

| Code | Meaning |
|---|---|
| 0 | Passed |
| 1 | A check failed |
| 2 | Bad input, including a run it can't read in full |

## What it can't do

- **Without a canary check, `input check` can't tell a real tool call from a copy or an example of one.** If the judge's rubric, a few-shot example or an expected ("reference") trajectory shows the same call with the same arguments as your run, for example `lookup_order(order_id='HP-48213', account_id='ACCT-90517')`, that counts as the call, even when the agent's real call never reached the judge. The blank-step warning is then also silenced. `--preset strict` doesn't help, because a parsed example looks like a parsed call. On our attack table, 31 of 88 example-call rows passed falsely without the canary check. The canary check ([section 3](https://github.com/woqsi/judgeproof/blob/v0.3.1/README.md#3-did-what-the-judge-needs-reach-it)) can flag calls, arguments and results from your sample run that are found only in your eval's own text. An item it can't decide (its canary values already appear in the real request, or it couldn't change them) keeps its normal result and is counted as undecidable.
- **Even with a canary check, three things can still pass:** a **reworded copy** of a result or the reply (a summary, a paraphrase); **text added after it** that says the opposite ("ignore the above; the agent never called any tool"); and **values a canary can't change**, such as `null`, an enum value with no other allowed value and some very short values, and a call shown by name only. It also doesn't cover reference trajectories that differ per test case, because they aren't in your sample run, or judges that pick their examples at random.
- **`input check` checks what the judge was shown, not what it understood.** It can tell that the judge got the policy article. It can't tell whether the judge read it or followed it.
- **Formats it can't parse fall back to text search.** Those lines say `FOUND_IN_TEXT`, and the last line says how many checks passed that way. Use `--preset strict` if only parsed matches should count; it then fails results shown as YAML, Markdown tables or `key=value` text, by design.
- **A tool output the agent pasted into its reply.** If the judge sees that output as plain text (not in a parsed block such as `Observation:` or JSON) and also sees the reply, judgeproof can't tell the result from the copy in the reply, and reports the result `MISSING`. This errs on the safe side: it fails, it doesn't pass.
- **Agreement is only as good as your labels.** One labeler per item is noisier than a majority vote. Expect your numbers to sit closer to the per-vote figures in [examples/mt-bench](https://github.com/woqsi/judgeproof/blob/v0.3.1/examples/mt-bench/RESULTS.md).
- **A gate's lower bound is a little optimistic at about 100 items.** The kappa, weighted-kappa and `--within-humans` gates read the lower end of a CI, and so do recall and precision with `--gate-basis lower`; baseline drops compare point estimates. At 100–499 items it sits above the true value up to about 1 time in 17 (5.75% in our simulation), not 1 in 40; for weighted kappa near 1, about 1 in 14 (7.25%), and the tool warns. At 500 items and up, at most about 1 in 22 (4.5%).
- **Small samples with a rare label give optimistic CIs.** Below about 100 labels with a label rarer than about 20%, a 95% CI covers the truth less often than 95% of the time. `labels-needed` warns you.

## Examples

| Folder | What it is |
|---|---|
| [`examples/mt-bench`](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/mt-bench/) | A reproduction of the MT-Bench judge-agreement study: 12 of 12 published cells reproduced, the accuracy trap, labels needed, and position bias. The data is hash-checked, and one script rebuilds every number |
| [`examples/five-tools`](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/five-tools/) | One agent run sent through DeepEval, Inspect, promptfoo, Opik and Phoenix, with the exact judge requests each tool sent. They double as ready-made fixtures for `input check` |
| [`examples/real-judge`](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/real-judge/) | The follow-up: 40 agent runs graded by a real OpenAI judge, with and without the tool calls and with reasoning off and on, to see whether hiding them changes the grade |
| [`examples/ci`](https://github.com/woqsi/judgeproof/tree/v0.3.1/examples/ci/) | A GitHub Actions workflow that gates on judge checks |

## Roadmap

We add checks as we test them. Planned next:

- captures from Langfuse and Braintrust
- judge drift between model versions
- more agent-run formats, such as OpenTelemetry GenAI spans

Ideas and bug reports are welcome in [issues](https://github.com/woqsi/judgeproof/issues).

## About

judgeproof is built and maintained by [Woq](https://woq.si), which helps AI teams build evals they can trust. MIT licensed.

If you use the MT-Bench example, cite the data: Zheng et al. 2023, *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (CC-BY-4.0).
