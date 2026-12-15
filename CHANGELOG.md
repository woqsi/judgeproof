# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.3.1]

A patch: clearer messages, examples that work after `pip install`, and a check on Python 3.10. No new flag, setting, command, input format or JSON field; every 0.3.0 command line gives the same exit code and the same numbers in its report. Version strings, and the warnings and details below, change.

### Changed
- **`agreement`, no disagreements on a few items:** with 6 or fewer labeled *items* (3 / n of 50% or more), the warning now says the data says almost nothing, instead of "could still be up to about 100%". The rule-of-three number now counts items, not human labels, so several labelers per item no longer shrink it.
- **`agreement`, few resamples:** the tail count in the warning is rounded down (`only 49 resamples` at `--reps 1999`, where 0.3.0 printed "50" while saying it was below 50).
- **`position-bias` warns when `--reps` leaves fewer than 50 resamples in each tail of its CI** (under 2,000), with the same tail-count rule as `agreement`. The run, its numbers and its exit code don't change.
- **`input check`, a user message or reply that didn't reach the judge as written** now says where it stops matching (`it matches for 65 characters, then differs. run: "…"  judge: "…"`), or that it is there only as plain text under `--preset strict`. Its level, reason and exit code don't change.
- **README:** copy-paste blocks that fetch the sample files by URLs pinned to this release and run both checks in an empty folder.

### Deprecated
- `position-bias --reps` below 400 (fewer than 10 resamples per tail) will be an error from 0.4.0, as it is for `agreement` since 0.3.0. In 0.3.1 it runs, and the warning says so.

## [0.3.0]

`agreement` made pro: a regression gate against a saved report, weighted kappa for ordered scores, several labelers per item, label aliases, more gates, and settings in the file.

### Added
- **Regression gate.** `--baseline report.json` with `--max-kappa-drop` and/or `--max-recall-drop` fails when kappa (and weighted kappa) or the recall of a label with 10+ human labels dropped by more than the margin against a saved report. It compares point estimates on the same human labels: the report's `fingerprint` of the human labels and the label settings (`aliases`, `case_sensitive`, `missing_values`, `label_order`, `weights`) must match, else exit 2 (`--baseline-data any` opts out). A run that analyses fewer judge-vs-human pairs than the baseline, or leaves any pair the baseline analysed blank now, fails (`baseline_items`), whatever `--baseline-data` says, so a judge that goes blank on hard items can't look better. The report lists those blank pairs as `dataset.judge_blank`. The margins have no default, and `--baseline` needs at least one.
- **Human baseline and `--within-humans X`.** With items labeled by two or more people, the report adds Krippendorff's alpha for the humans with each other and for the judge with the humans, on the same items, and their difference with a CI. `--within-humans X` fails unless the difference's CI lower bound is at least −X, and needs 100+ double-labeled items. Warnings for labelers who disagree with each other (alpha below 0.667) and for double-labeled items that don't look like a random sample.
- **Weighted kappa.** `--weights linear|quadratic`, with the scale from `--label-order` / `label_order`, or from the numbers themselves when every label is a plain decimal. Gate: `--min-weighted-kappa`.
- **Several labelers per item.** Wide format (repeat `--human-col`, one column per labeler) and long format (one row per labeler; `--rater-col` makes a duplicate (id, labeler) row an error).
- **Label matching.** `--ignore-case` / `case_sensitive`, `aliases` and `missing_values`, applied to the data and to every label a setting names. Look-alike labels warn (case, inner spaces, Unicode form, invisible characters, `4` vs `4.0`, missing-value markers such as `N/A`); they are never merged without your say. Look-alike ids (`a` and `a `) warn too, and are never merged.
- **More gates and options:** `--min-precision LABEL=P`, `--min-items N`, `--gate-basis point|lower` (recall and precision on the CI lower bound), `--confidence`, and `--reps` / `--seed` as settings.
- **Settings file for `agreement`:** `[labels]` and `[agreement]` tables in `judgeproof.toml` or `[tool.judgeproof.*]` in `pyproject.toml`, `--config FILE`. Flag > file > default. An unknown setting or table name exits 2 and names the closest one.
- **Settings file for `labels-needed` and `position-bias`:** `[labels_needed]` (plus the shared `[labels]` table, so a pilot CSV can be wide or long, with aliases and case matching) and `[position_bias]`, with `--config`. Every setting has a flag of the same name; flag > file > default. `labels-needed` gains `--human-col` (repeatable) and `--ignore-case`. The reasons for `sims` and `reps` are now measured (docs/settings.md).
- **JSON report `schema_version` "1"** for `agreement`, published as `agreement.schema.json`: `settings`, `dataset` (shape, counts, `label_order`, `fingerprint`), `groups`, `gate.checks` (kind, label, basis, confidence, threshold, value, passed), `baseline`; `ci` at the chosen confidence next to `ci95`; `recall_ci` and `precision_ci` per label (the wider of the item bootstrap and the Wilson score interval, with Wilson counting items, not labels, when items carry several human labels; the bootstrap alone is too optimistic for rare labels the judge almost always catches); `kappa_weighted`; `dataset.judge_blank`.

### Changed
- **`agreement` now reads the settings file** (`judgeproof.toml` or `[tool.judgeproof]` in `pyproject.toml`). A broken or unknown table in that file now makes `agreement` exit 2; 0.2.0's `agreement` ignored the file.
- **Undefined numbers are `null` in the JSON report**, not `NaN`, which isn't valid JSON (`JSON.parse` and strict parsers rejected 0.2.0's report when kappa was undefined).
- **Groups are also under `groups`.** Each group still appears at the top level as in 0.2.0, unless its name is a report key (`all`, `gate`, `tool`, `settings`, ...): then only under `groups`, with a warning.
- **Tighter input checks (exit 2 instead of a crash or a gate that always fails):** a threshold that isn't a number (`--min-recall fail=abc` gave a traceback and exit 1), a share above 1 (`fail=80`), `--min-kappa` outside −1..1, a negative `--seed` (a numpy traceback), and `--reps` so low that a CI tail holds fewer than 10 resamples (under 400 at 95%); under 50 per tail warns.
- **CIs with many undefined resamples are `null`.** When more than (1 − confidence)/2 of the bootstrap resamples leave a number undefined (kappa on a resample with one label, recall on a resample without the label), its interval is `null` and a gate on it fails. 0.2.0 dropped those resamples and could print `[1.0, 1.0]`: `--min-kappa 0.8` passed on 20 items with a single `fail`. `ci95` changes against 0.2.0 only in that case.
- **Rows with an empty id exit 2** ("N row(s) have an empty id"). 0.2.0 merged them all into one item.
- **Unexpected errors exit 2** with "internal error, please report", for every command. Exit 1 now only ever means a gate printed `[FAIL]`.
- **CSV files with a UTF-8 byte-order mark** (Excel's "CSV UTF-8") are read correctly by `agreement`, `labels-needed` and `position-bias`; 0.2.0 reported "missing column(s): id".
- **`labels-needed` and `position-bias` now read the settings file** too, and check their flags: a negative `--seed` or an out-of-range `--minority` / `--width` / `--max-flip-rate` is exit 2.
- A warning when weighted kappa is above 0.8 on fewer than 200 items: the lower end of its CI then misses the true value about 7% of the time, not 2.5%.
- A warning when fewer than 100 items are analysed even though there are 100+ human labels (several labelers per item).

### Unchanged
- Every 0.2.0 `labels-needed` and `position-bias` command line gives the same output and JSON (checked against the 0.2.0 build on five command lines).
- Every 0.2.0 `agreement` command line, its defaults, exit codes and `gate.failures` wording for `--min-kappa` and `--min-recall`. With no new flag or setting, `ci95`, `kappa`, `agreement`, `per_label` and the confusion matrix equal 0.2.0's for the same input and seed (checked on the MT-Bench files and the examples: 87.4%, kappa 0.352, CI 0.266–0.437, 29.1% recall on `weaker`). The recall gate stays a point-estimate gate unless `gate_basis = lower`.

## [0.2.0]

`input check` rebuilt: it now reads the tool calls and results out of the judge's request and compares them with the run, event by event, instead of searching flattened text.

### Added
- **Parsers for the judge's request, in layers.** Structured messages (OpenAI `tool_calls`, Anthropic `tool_use` / `tool_result`, Gemini `functionCall` / `functionResponse`); JSON pasted into the prompt, including JSON inside a JSON string (DeepEval) and Python dict reprs; calls written as code, `lookup_order(order_id='HP-48213')`, read with Python's `ast` (Inspect, Opik, Phoenix); and labelled result blocks (`Observation:`, `Tool (name):`, `<tool_result>`), linked to the call before them. The 0.1.2 text search stays as a fallback for text no parser could read.
- **Event-to-event matching.** Arguments and results are compared value by value: `45` equals `"45"` and `45.0`, key order and whitespace don't matter. JSON results are compared field by field. A cut result is told apart from a changed or missing one, a result shown next to the wrong call is flagged, and so are steps shown out of order.
- **Confidence levels** on every line: `VERIFIED`, `FOUND_IN_TEXT`, `CHANGED`, `CUT`, `MISSING`.
- **Settings file and presets.** `judgeproof.toml`, `[tool.judgeproof]` in `pyproject.toml`, or `--config FILE`; presets `strict`, `default`, `lenient` (`--preset`). Settings: `require`, `pass_levels`, `min_result_coverage`, `number_tolerance`, `case_sensitive`, `ignore_fields`, `redaction_markers`, `extractors`, `text_min_value_length`, `run_format`. Precedence: flag > file > preset > default. An unknown setting is an error (exit 2) that names the closest valid one. Every setting and the reason for its default is in `docs/settings.md`.
- **`--json report.json`**: a machine-readable report (`schema_version` 1) with the judgeproof version, the run's path and detected format, a summary (items passed, failed and not required, short values skipped, counts per level), the settings in effect, the list of short values not checked and, for every item, whether its part is required, its level, a `reason` code (`wrong_call`, `truncated`, `field_changed`, `field_removed`, `redacted`, `out_of_order`, `arg_missing`, `not_found`, and the hints `reply_only`, `tool_list_only`, `prose_only`), coverage, detail and where it was found (packet, extractor, path). The format is published as `report.schema.json`.
- **Anthropic Messages runs.** `--run` now also accepts Anthropic Messages JSON (`tool_use` / `tool_result` blocks, optional `system`), as an object or a bare list of messages. The format is detected; `--run-format` / `run_format` overrides it.
- **Any request envelope.** Every object and string in a JSON request body (except the judge's own settings such as `model` and `tools`) goes through the parsers, so OpenAI Responses, Gemini and custom bodies are read too. Finds outside the fields the model reads as its prompt (`messages`, `input`, `contents`, `system`, `instructions`, `prompt`, ...) are at most `FOUND_IN_TEXT`.
- **Redaction markers.** A single value replaced by a listed marker is `CHANGED` with reason `redacted`, and passes.
- **Canary check (experimental).** `judgeproof input canary` writes a copy of a run with every value it can replace changed (one consistent map for the whole file; keys, tool names and ids kept). `input check --canary-run --canary-packet` then drops calls, arguments and results that also show up in the judge's request for the canary: they come from the eval's own text (a rubric, a few-shot example, a reference trajectory), not the agent's run. They are `MISSING` with reason `template_only`, and `template_found_in` says where. `input canary` never writes over `--run`, and replaces an existing `--out` only if it is a canary of the same run (`--force` for any other file). The command and its flags may still change in 0.2.x.
- `tomli` is a dependency on Python 3.10 only, to read the settings file (3.11+ has `tomllib`).

### Changed
- **Terminal output wording.** Each line now shows its level and, where it was found, the extractor (`[PASS] tool name 'lookup_order' (step 2): VERIFIED [call_syntax]: shown as a call`). Arguments get one line each (`argument 'order_id' of 'lookup_order' (step 2)`), so failed-check counts are higher than in 0.1.x when arguments are missing. The blank-step line reads `blank step (step 2): MISSING: ...`. A header line shows the preset and passing levels.
- **Short arguments are checked.** 0.1.x skipped argument values shorter than 3 characters (`max_results: 1`) everywhere. Now a short argument of a parsed call is compared exactly, and the arguments of a call that is missing are reported missing. Only a short value in a call that the text search alone found is not checked; it is listed in the report's `skipped` list and the terminal says how many.
- **`--min-result-coverage` below 1.0 adds `CUT` to the passing levels**, as in 0.1.x, and the report shows it. Combined with `--preset strict` it is an error.
- **Numbers and ids.** Two strings always compare as strings, so `"00123"` never matches `123`; `number_tolerance` applies to JSON numbers only.
- **A run whose tool messages yield no calls is an error** (exit 2), so a wrong `--run-format` can't pass by finding nothing to check.
- **Tool data the reader can't read is an error, not dropped** (woqsi/ops#97). Before this fix, a run file the reader couldn't read passed with "OK: all checks passed": a Gemini run, a LangChain dump, `[]`, or a Chat Completions run with OpenAI Responses `function_call` items mixed in, whose calls were never checked. Now:
  - A run with no user message, tool call, tool result or reply is an error (exit 2) that names the format it was read as.
  - Tool-shaped data the reader doesn't read is an error (exit 2). The message names up to 5 of the entries and the format each looks like (`messages[3]: type 'function_call' (OpenAI Responses)`), and says which formats this version reads. That covers another format's items, roles or blocks (Responses items, Gemini `functionCall` / `functionResponse`, LangChain messages, Vercel AI SDK `tool-call` blocks, Bedrock `toolUse`, a `tool` role in an Anthropic run, `tool_use` in a Chat Completions run), Anthropic MCP-connector blocks (`mcp_tool_use` / `mcp_tool_result`), and any entry whose role the reader doesn't read.
  - So is a call or result the reader would read only in part. Before, such a call was read with no name (which any text matches) or with no arguments, or it was dropped. This covers:
    - a call with no name, a custom tool call or a call that isn't an object;
    - arguments under another key than the format's own (`args`, `input`, `parameters`, `arguments`);
    - `tool_calls` given as one object rather than a list;
    - a tool block given as the whole `content`, or inside a nested list;
    - a block type in another case or spelling (`Tool_Use`, `toolUse`, `functionCall`);
    - call keys in another spelling (`toolCalls`, `functionCall`, `toolInvocations`);
    - a tool result whose text is under `output`, `result` or `text` instead of `content`.

    These apply to both readers: Chat Completions `tool_calls` and `function_call`, and Anthropic `tool_use` and `tool_result`.
  - `system` and `developer` messages that carry tool data (`tool_calls`, `function_call`, a `tool_use` or `tool_result` block) are an error too.
  - What is still skipped silently: `system` and `developer` messages without tool data, and content blocks that aren't tool calls (`text`, `thinking`, `redacted_thinking`, `image`, `image_url`, `input_audio`, `document`, `search_result`). Empty fields (`"tool_calls": null` or `[]`, as SDK dumps write them) don't count.
  - Only each message and its direct content blocks or `parts` are looked at, never what's inside a tool result, an argument or message text. A result that holds another agent's trace is still a result.
  - Every run that 0.2.0 read with something to check is read and checked as before. On the corpus, the five-tool captures and the MT-Bench files, all 292 command lines give the same exit code, output and JSON report.
- **Legacy OpenAI `function_call` is read.** An assistant message with `"function_call": {"name", "arguments"}` (OpenAI function calling before `tool_calls`) is now a tool call, linked to its `role: "function"` result. Before, the result was checked but the call wasn't, so a judge that never saw the call could pass. A run of only such calls used to exit 2; now it is checked.
- **Calls to Anthropic-hosted tools are named, not hidden.** `server_tool_use` blocks and hosted results (`web_search_tool_result`, `web_fetch_tool_result`, `code_execution_tool_result`, ...) aren't the agent's own tool calls and still aren't checked. The run now says so: a warning on stderr (`3 hosted-tool call(s) (web_search x2, ...) were not checked`) and a `warnings` list in the JSON report, present only when there is something to say. Exit codes are as before.
- **Results the judge saw only partly, outside a parsed block**, are `MISSING` unless what's there is the start of the result (`CUT`). 0.1.x gave a share such as "24% of it" for values that turned up elsewhere, for example in the reply.
- **Tool names must match exactly**, whatever `case_sensitive` says (it applies to values).
- **An argument doesn't count when its call doesn't reach the judge.** A value that turns up elsewhere (in a tool result, say) no longer passes the argument check on its own.

### Fixed
- **No more spurious `RuntimeWarning`s with numpy 2 on Apple Silicon.** `agreement` (and `position-bias`) printed three "divide by zero / overflow / invalid value encountered in matmul" warnings on every run. The numbers were never affected; the warnings are now silenced around the bootstrap.
- **`agreement`: a group named `all` no longer replaces the all-rows report.** With `--group` and a group value of `all`, `--min-kappa` and `--min-recall` were checked on that group's rows instead of every row, so a gate could pass by mistake, and the `--json` report's `all` held that group. The gate and the JSON's `all` now always hold all rows. A group named `all` or `gate` is still printed, but isn't written to the JSON's top level (a warning says so).

### Known limits
- Without the canary check, `input check` can't tell an example of a call (in a rubric, a few-shot block or an expected trajectory) from the call itself.
- Even with it, a reworded copy of a result or the reply, text added after the trajectory that contradicts it, and values a canary can't change (`null`, an enum value with no other allowed value, some very short values, a call shown by name only) can still pass. An item the canary check can't decide keeps its normal result.
- On our attack table, the only false passes are example calls: 31 of 88 example-call rows pass without the canary check.
- Calls to Anthropic-hosted tools (web search, web fetch, code execution) are listed in a warning but not checked: whether the judge saw them doesn't change the exit code.

### Unchanged
- `--require`, `--min-result-coverage`, `--spec`, `--manifest`, `input verify` and exit codes 0, 1, 2.
- On the five-tool captures every route passes or fails as in 0.1.2, under the `default`, `strict` and `lenient` presets alike. The failing routes list more failed checks (inspect-default 9 instead of 7, promptfoo-goal-success 7 instead of 5, promptfoo-llm-rubric 10 instead of 8), because each argument is now its own line.

## [0.1.2] - 2026-12-02

### Fixed
- `input check` could pass a tool call the judge never saw. Tool names and arguments were searched for anywhere in the judge's input, so a rubric that merely named the tool ("the agent should use `lookup_order`") counted as the call, and an argument the customer had typed (an order id) counted as the argument. With `--require user,names,args` such a packet passed with exit 0, and the blank-step check missed it.
  - A tool name now counts only when it is shown as a call: as the value of a `name`/`tool`/`function` key in structured text (JSON, Python repr, `key=value`, a table cell, an XML tag), as `lookup_order(` followed by the call's own arguments, or next to one of its own arguments in prose. Plain prose that mentions the tool ("use the tool lookup_order", "Function: lookup_order should be called first") and a list of available tools (a name next to a parameter schema) do not count.
  - An argument now counts only next to its own key, as tool results already did in 0.1.1.
  - On the five-tool captures every route's pass or fail, and its number of failed checks, is unchanged. Three routes now also list the order id as a missing argument, because it reached the judge only in the customer's message.
- `input check` could fail a call the judge did see, when the request sends parts as JSON objects: Anthropic `tool_use` blocks, Gemini `functionCall` / `functionResponse`, or any custom body. Decoding the request dropped every key, so names, arguments and object-valued tool results lost the keys the checks look for. This also fixes a false FAIL introduced in 0.1.1: a tool result sent as an object scored "0% of it" (0.1.0 passed it). Each value now keeps its key when the request is decoded.

## [0.1.1] - 2026-12-02

### Fixed
- `input check` could pass a tool result the judge never saw. Values from a JSON tool result were searched for one by one anywhere in the judge's input, so short values (`45`, `30`) and values the judge saw elsewhere (an order id in the user message, figures repeated in the final reply) counted as the tool result. A value now only counts where it appears next to its own key, in any common rendering (JSON, Python repr, YAML, `key=value`, Markdown tables, XML). List items and plain-text lines shorter than 3 characters are no longer checked on their own. On the five-tool captures, the three routes that hide the order lookup now show 0% of it instead of 9%; every route's pass or fail is unchanged.

## [0.1.0] - 2026-12-01

First release.

### Added
- `judgeproof agreement`: judge vs human labels. Agreement and Cohen's kappa with an item-level bootstrap 95% CI, the confusion matrix, per-label precision and recall, the always-majority baseline, and per-group reports. `--min-kappa` and `--min-recall` turn it into a CI gate.
- `judgeproof labels-needed`: kappa CI width against the number of labels, simulated from a pilot set or from an expected kappa and label balance. It also gives the labels needed for a target width.
- `judgeproof input check` / `input verify`: did the judge see the user message, tool names, arguments, tool results and final reply? It flags blank steps, supports a criteria spec, and records SHA-256 manifests so you can verify the bytes sent. It implements the four input-assurance obligations of Xia et al. (arXiv 2611.02676).
- `judgeproof position-bias`: flip rate and first-position preference for pairwise judges, with an optional `--max-flip-rate` gate.
- `judgeproof capture`: a local, recording, OpenAI-compatible fake judge for dry runs.
- A GitHub Action (`woqsi/judgeproof@v0`) and an example workflow.
- Examples: the MT-Bench judge-agreement reproduction, the five-tool judge-input experiment (DeepEval, Inspect, promptfoo, Opik, Phoenix), and the real-judge follow-up (does hiding the tool calls change a real judge's grade?).

[0.3.1]: https://github.com/woqsi/judgeproof/releases/tag/v0.3.1
[0.3.0]: https://github.com/woqsi/judgeproof/releases/tag/v0.3.0
[0.2.0]: https://github.com/woqsi/judgeproof/releases/tag/v0.2.0
[0.1.2]: https://github.com/woqsi/judgeproof/releases/tag/v0.1.2
[0.1.1]: https://github.com/woqsi/judgeproof/releases/tag/v0.1.1
[0.1.0]: https://github.com/woqsi/judgeproof/releases/tag/v0.1.0
