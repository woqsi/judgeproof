# Does the judge see the tool calls? Five eval tools, one agent run

Experiment behind Woq's blog post [LLM-as-a-judge for agents: does it see the tool calls?](https://woq.si/blog/llm-as-a-judge-tool-calls/). Run on 2026-11-13. All code here is MIT-licensed (see the repository's `LICENSE`). The fake judge and the checker used here are now the package's `judgeproof capture` and `judgeproof input` commands; their output is unchanged.

## Summary

When an LLM judge grades an agent, something has to render the agent's run (tool calls, arguments, results) into the judge's prompt. Xia et al. (2026) found that in one research pipeline this step silently dropped every tool call: 53 of 60 judged steps reached the judge blank, and the pipeline's hash checks still passed.

We checked what five popular open-source eval tools actually send to their judge. We wrote one support-bot run by hand: the bot looks up an order, then reads a long help-center article whose last paragraph holds the rule for a $10 credit. Then we pushed the run through each tool's agent-judging feature, with each tool's judge pointed at a local recording server that saves exactly what it receives and always answers "pass". No model was called; this experiment measures inputs only. ([`../real-judge/`](../real-judge/) repeats the key comparison with a real judge.)

**What we found:**

1. **No tool cut anything short.** Wherever a tool passed the long article on, all 9,892 characters arrived.
2. **The differences come from what each tool chooses to send.**
   - **DeepEval:** sends everything.
   - **Inspect:** by default its judge sees only the customer's question and the bot's final reply, with no tool calls. One documented setting (`include_history=True`) sends everything.
   - **promptfoo:** its trace-reading judge gets the tool *names* and the final reply, but not what went into the tools or what came back. Its general-purpose `llm-rubric` judge gets only the final reply.
   - **Opik and Phoenix:** their agent judges don't read the run at all. You write the text yourself, and they pass it on intact.
3. **This matters because a judge can't check what it doesn't see.** Our rubric asked whether the bot "promises a store credit only if the help-center policy allows it". Three of the eleven routes asked the judge that question without ever showing it the policy.

## The paper

- **Citation:** Boming Xia, Qinghua Lu, Runze Li, Dino Sejdinovic, Liming Zhu. "Does the Judge See What the Evaluation Requires? Input Assurance for LLM Agent Evaluation." arXiv [2611.02676](https://arxiv.org/abs/2611.02676), submitted 2 Nov 2026.
- **Affiliations** (from the paper): Responsible AI Research Centre, Adelaide University; CSIRO; UNSW Sydney.
- **Funding and conflicts:** The paper has no funding, acknowledgement or competing-interest statement. A search found no author tied to an eval company.
- **Artifacts:** The paper links an anonymised artifact repository (anonymous.4open.science/r/evaluation-artifact-342B/) with study plans, observations and scripts. We have not downloaded it.
- **Finding:** In their pipeline, the renderer that turns an agent run into a text packet for the judge omitted every structured tool call, so 53 of 60 judged steps reached the judge blank while hash checks passed. Restoring the calls cut their error-flag contrast from 13 to 2. In integration tests, a stub standing in for the judge read a failed build's packet, and a copy that changed after staging.
- **The four obligations they propose:**
  1. Required content survives rendering.
  2. Each checker covers the requirements assigned to it.
  3. A failed check blocks later use.
  4. The judge reads the same bytes that were last checked.

## Method

**The run** (`run/build_run.py` → `run/support_run.json`):
- **Hand-written:** No model generated it.
- **Messages:** It is an OpenAI-style chat transcript: system prompt, customer message, two tool calls and the final reply.
  - `lookup_order(order_id, account_id)` returns the order status and new delivery date.
  - `search_help_center(query, max_results)` returns a 9,892-character article. The credit rule is in its last section.
- **Tracers:** Each part carries a unique tracer string (`run/canaries.json`), for example the account ID `ACCT-90517` appears only in the tool arguments. Finding a tracer in a judge prompt proves that part arrived. `analyze.py` also measures how much of the article arrived, line by line.

**The fake judge** (`judgeproof capture`, originally `fake_judge/server.py`; standard library only):
- **What it is:** A local OpenAI-compatible server.
- **What it records:** The exact request bytes (`*.request.json`), a readable copy (`*.prompt.txt`) and metadata, under `captures/<route>/`.
- **What it returns:** A fixed "pass" shaped so each tool can parse it (a minimal object for JSON-schema requests, a function call when one is forced, `GRADE: C` text otherwise). The verdicts in this experiment therefore mean nothing; only the inputs matter.

**Tools and routes:**
- **Which routes:** For each tool we used its documented agent or tool-call judging feature, configured as its docs show. The only change was the judge's base URL, which points at the fake judge.
- **Model names:** Each tool used the judge model name from its default or its docs. The name doesn't change what is sent.
- **"Who turns the run into text":** This column says whether the tool builds the judge's text from a structured run ("tool") or takes text you prepare ("you"). For "you" routes we passed everything the evaluator's fields ask for, so those rows test whether the tool delivers it intact. They do not test any renderer.

**Versions** (`versions.json`; Python 3.11.7):

| Tool | Version |
|---|---|
| DeepEval | 4.3.4 |
| Inspect (`inspect_ai`) | 0.3.289 |
| Opik | 2.2.143 (LiteLLM 1.105.7) |
| Arize Phoenix evals (`arize-phoenix-evals`) | 3.10.0 |
| promptfoo | 0.125.1, run on Node v22.23.5 |

Each Python tool has its own venv, pinned in `tools/<tool>/requirements.lock.txt`. promptfoo is pinned in `tools/promptfoo/package-lock.json`.

**Isolation:**
- The API key is fake, so real OpenAI would reject it.
- Each tool's telemetry is switched off.
- All outbound HTTP(S) goes to a dead proxy; only 127.0.0.1 is reachable.

## Results

The table is generated by `analyze.py` from `captures/` (`results_table.md`, `results.json`). "yes" means every tracer for that part reached the judge in at least one of the tool's judge calls.

| Tool | Route | Who turns the run into text | Judge calls | Tool names | Arguments | Tool results | Long result kept | User message | Final reply |
|---|---|---|---|---|---|---|---|---|---|
| DeepEval | TaskCompletionMetric, test case with tools_called | tool | 2 | yes | yes | yes | all | yes | yes |
| DeepEval | TaskCompletionMetric, traced agent (@observe) | tool | 2 | yes | yes | yes | all | yes | yes |
| Inspect | model_graded_qa(), default settings | tool | 1 | **no** | **no** | **no** | none | yes | yes |
| Inspect | model_graded_qa(include_history=True) | tool | 1 | yes | yes | yes | all | yes | yes |
| Opik | AgentTaskCompletionJudge (we passed the whole run as JSON) | you | 2 | yes | yes | yes | all | yes | yes |
| Opik | TrajectoryAccuracy (we passed both steps in full) | you, in Opik's step format | 1 | yes | yes | yes | all | yes | yes |
| Phoenix | ToolInvocationEvaluator | you | 1 | yes | yes | **no** | none | yes | **no** |
| Phoenix | ToolResponseHandlingEvaluator | you | 1 | yes | yes | yes | all | yes | yes |
| Phoenix | ToolSelectionEvaluator | you | 1 | yes | yes | **no** | none | yes | **no** |
| promptfoo | trajectory:goal-success (reads the OpenTelemetry trace) | tool | 1 | yes | **no** | **no** | none | **no** | yes |
| promptfoo | llm-rubric | tool | 1 | **no** | **no** | **no** | none | **no** | yes |

The exact prompts each judge received are in `captures/<route>/`.

### Tool by tool

**DeepEval** (`tools/deepeval/run_deepeval.py`)
- **Both routes:** `TaskCompletionMetric` sent the whole run to the judge: tool names, arguments and full results, as JSON. The traced route is the one DeepEval's docs recommend for agents.
- **Two-step design:** The judge is called twice.
  - The first call reads the run and writes a short "task" and "outcome" summary.
  - The second call, which gives the score, sees only that summary (`0002`/`0004`, about 1,100 characters, none of the run's tracers).
- **What that means:** The verdict depends on what the first call chose to write down. With our fake judge the summary is a placeholder; with a real model, how much policy detail it keeps is untested here.

**Inspect** (`tools/inspect/run_inspect.py`)
- **Default:** `model_graded_qa()` shows the judge only the sample's original input (the customer's question) and the final reply.
  - This matches its docstring: `include_history` "Defaults to False, which presents only the original sample input."
  - Our rubric asks about the order lookup and the policy, but the judge sees neither.
- **With history:** Setting `include_history=True` sends the full run, with each call as `lookup_order(order_id='HP-48213', account_id='ACCT-90517')` and each result labeled `Tool (lookup_order):`.
- **Both modes** leave out the system prompt.

**Opik** (`tools/opik/run_opik.py`)
- **AgentTaskCompletionJudge:** Takes a single `output` string that you write. Opik does no rendering of its own. We passed the whole run as JSON and all of it arrived.
  - The first of its two calls generates G-Eval steps and contains none of the run.
- **TrajectoryAccuracy:** Takes the thought/action/observation steps you supply and lays them out as `Step 1: Thought / Action / Observation`. Nothing was trimmed.
- **Not tested:** Opik's newer trace-reading judge (`LLMJudge` in "agentic" mode inside test suites) runs against the Opik server.
  - From its source (`opik/evaluation/suite_evaluators/agentic/compression/trace_compressor.py`), not from a run, it has three tiers:
    - Under about 8,000 tokens, the trace goes in full.
    - From 8,000 to 50,000 tokens, every string over 1,000 characters is shortened.
    - Above 50,000 tokens, only a skeleton of span names and types goes.
  - In every tier the judge gets tools to read the rest.
  - We have not run it.

**Arize Phoenix** (`tools/phoenix/run_phoenix.py`)
- **How they work:** The three tool-calling evaluators take named text fields that you fill in.
- **Selection and invocation:** `ToolSelectionEvaluator` and `ToolInvocationEvaluator` ask only for the user input, the available tools and the tool calls. They don't ask for results or the final reply. That is by design: they judge the choice of tool and its arguments, not the outcome. Their "no" cells reflect this, not a defect.
- **Response handling:** `ToolResponseHandlingEvaluator` asks for the tool call, the tool result and the output. Everything we passed arrived in full.
- **Not tested:** Phoenix's documented trace workflow (pull spans from a Phoenix server, map span fields to these inputs). It needs the Phoenix server and its result depends on which span fields you map.

**promptfoo** (`tools/promptfoo/`)
- **`trajectory:goal-success`:** Reads the run's OpenTelemetry trace. Our replay provider sent standard GenAI spans: `execute_tool` spans with `gen_ai.tool.name`, `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`.
  - The judge received a "summarized execution trajectory": step number, type and name for each span, plus the final output and the goal you write.
  - Tool arguments and results were not in it, and neither was the customer's message.
  - promptfoo's docs say it "summarizes the traced trajectory, includes the final output" but don't say what the summary leaves out.
  - In the code (`summarizeTrajectoryForJudge`), arguments are extracted for the deterministic `trajectory:*` assertions but not passed to the judge. After merging repeated steps, runs longer than 24 steps keep only the first 12 and last 12.
- **`llm-rubric`:** The judge sees the output and the rubric only. promptfoo's docs show how to add test variables to the rubric or replace the grader prompt (`rubricPrompt`).
- **Not tested:** `agent-rubric`, which needs a coding-agent grader such as the Codex or Claude Agent SDKs.

**Langfuse:** Not tested. Its LLM-as-a-judge evaluators run server-side (self-hosted or Langfuse Cloud), so capturing their input needs a running Langfuse server rather than a local script. Planned for a later release.

## The checker: `judgeproof input`

An MIT-licensed, standard-library-only check that turns the paper's four obligations into checks you can run in CI. It reads the agent run as OpenAI-style messages and what the judge received: captured request bodies, for example from `judgeproof capture` in a dry run, or rendered prompt text.

| Obligation | Command | What it checks |
|---|---|---|
| 1. Required content survives rendering | `check` | Every user message, tool name, argument value (3+ characters), tool result (share present; default must be 100%) and the final reply appear in the judge's input. It also flags "blank steps": tool-call-only steps that reached the judge with none of their calls. |
| 2. Checkers cover their requirements | `check --spec spec.json` | Each judging criterion lists the parts of the run it needs. The check fails if no enabled check covers one. Example: `checker/example/spec.json`. |
| 3. A failed check blocks later use | `check` exit code | Exit 1 on any failure, so CI stops before the judge's score is used. |
| 4. The judge reads the bytes last checked | `check --manifest m.json`, then `verify --manifest m.json --packet sent.json` | Records the SHA-256 of each checked packet, then confirms the bytes actually sent match. |

On this experiment's captures (`checker_results.txt`), each route is held to what its criterion needs.
- **Blocked:** Inspect's default, promptfoo's `trajectory:goal-success` and promptfoo's `llm-rubric`.
- **Passed:** Every other route. The Phoenix selection and invocation routes are held only to user message, names and arguments.
- **Example blocked output:**

```
$ judgeproof input check --run run/support_run.json --packet captures/inspect-default/0005-chat_completions.request.json
Obligation 1: required content survives rendering (1 judge packet(s))
  [PASS] user message (step 1): present
  [FAIL] tool name 'lookup_order' (step 2): missing: 'lookup_order'
  [FAIL] arguments of 'lookup_order' (step 2): missing: 'HP-48213', 'ACCT-90517'
  [FAIL] result of 'lookup_order' (step 3): 0% of it
  ...
  [FAIL] blank step: step 2: assistant step with only tool calls reached the judge with none of them
Obligation 3: a failed check blocks later use
  BLOCK: 7 check(s) failed; exit 1 so the pipeline stops before using the judge
```

(judgeproof 0.1.0 showed "9%" here: it counted the order number, which also appears in the customer's message, as part of the tool result. From 0.1.1 a value in a JSON tool result only counts where it sits next to its own key.)

**What the checker can't do:**
- **It searches for text.** It can't tell whether a judge understood what it saw.
- **The spec is self-reported.** Obligation 2 is only as good as the spec you write.
- **It needs the actual sent bytes.** For obligation 4, you must capture what was actually sent: a proxy, a log of request bodies, or a fake-judge dry run.

## Caveats

- **The fake judge's verdicts are meaningless.** Every score above is a byproduct. Only the captured inputs are evidence.
- **Two-step judges were not fully exercised.** DeepEval's second (scoring) call saw the fake judge's placeholder summary. With a real model, what the scoring call sees depends on that model's summary.
- **This is one hand-written run:** two tool calls and a 9,892-character result. Longer results, many-step runs, parallel calls, images and multi-agent hand-offs were not tested. Opik's suite judge and promptfoo's trajectory summary have length rules (see above) that our run was too short to trigger.
- **"You" rows test delivery, not rendering.** For Opik and Phoenix we chose what to pass, as complete as each evaluator's fields allow. A user who passes less gets less.
- **Documented routes and defaults.** We used each tool's documented agent-judging route with default settings, plus the one documented option that changes inputs (Inspect's `include_history`). Other configurations may send more, for example promptfoo's `rubricPrompt`, Phoenix's span mappings or DeepEval's other agent metrics.
- **Not tested:**
  - Langfuse.
  - Opik's agentic test-suite judge (needs the Opik server).
  - Phoenix's server-side trace workflow.
  - promptfoo's `agent-rubric`.
  - DeepEval's other agent metrics, such as `ArgumentCorrectnessMetric` and `PlanAdherenceMetric`.
- **Versions move fast.** These are current releases as of 2026-11-13. Re-check before relying on them.
- **Node version.** promptfoo 0.125.x needs Node ≥ 22.22. If the system Node is older, `tools/promptfoo/get_node.sh` fetches Node 22.23.5 from nodejs.org, checks its SHA-256, and keeps it in `work/`.

## Conflicts of interest

- **Woq sells eval services** (judge validation and CI gates) to startups.
- **No business ties** (as of 2026-11-13): Woq has no partnership, partner application, payment, investment, advisory or affiliate deal with any of the six tools or their owners.
  - **promptfoo:** OpenAI agreed to buy it (announced 9 Mar 2026).
  - **Langfuse:** owned by ClickHouse since 16 Jan 2026.
  - **Phoenix:** Arize is owned by Dynatrace.
  - **DeepEval:** made by Confident AI (independent).
  - **Opik:** made by Comet (independent).
  - **Inspect:** made by the UK AI Security Institute.
- **Disclosures:**
  - Woq pays OpenAI for API use.
  - Woq may apply to the Langfuse (ClickHouse), Comet and Arize partner programs in future.

## Rerun

From this folder, on macOS or Linux with `python3.11`, `curl` and `npm`:

```bash
./run_all.sh
```

This rebuilds the run, creates fresh venvs from the lock files, runs `npm ci`, starts the fake judge, runs all five tools, then writes `captures/`, `versions.json`, `results.json`, `results_table.md` and `checker_results.txt`. It took a few minutes here and needs about 2 GB of disk.

To reuse the existing environments:

```bash
SKIP_INSTALL=1 ./run_all.sh
```

Single steps:

```bash
judgeproof capture --port 8765 --out captures
```

```bash
python3.11 -I analyze.py captures
```

```bash
judgeproof input check --run run/support_run.json --packet captures/inspect-history/0006-chat_completions.request.json
```

**Reproduced:** The full run from freshly created venvs gave the same table as the development run (`diff` of the two tables: identical).

## Files

| Path | What it is |
|---|---|
| `run/build_run.py`, `run/support_run.json`, `run/canaries.json` | The hand-written run and its tracer strings |
| `judgeproof capture` (package) | The recording fake judge |
| `tools/<tool>/` | One test per tool, plus its pinned dependencies |
| `captures/<route>/` | Exact judge requests (`.request.json`), readable copies (`.prompt.txt`), metadata |
| `analyze.py`, `routes.json` | Builds the table from the captures |
| `results_table.md`, `results.json`, `versions.json`, `checker_results.txt` | Outputs |
| `judgeproof input` (package), `checker/example/spec.json` | The checker and an example spec |
| `run_all.sh` | One-command rerun |
| `work/` | Scratch: logs, tool state, portable Node (not needed to read the results) |
