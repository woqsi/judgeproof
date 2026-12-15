# Settings

Every judgeproof command works without any settings. This page lists the settings you can change, the default of each one, and why the default is what it is. The first part covers `input check`; [`agreement`](#agreement), [`labels-needed`](#labels-needed) and [`position-bias`](#position-bias) follow.

## Where settings come from

From highest to lowest priority:

1. **Command-line flags**: `--require`, `--min-result-coverage`, `--run-format`, `--preset`.
2. **A settings file**. judgeproof uses the first one it finds:
   - the file given with `--config FILE`;
   - `judgeproof.toml` in the current folder;
   - a `[tool.judgeproof]` table in `pyproject.toml` in the current folder.

   Only the current folder is searched, and only the first file found is read.
3. **The preset** (`strict`, `default` or `lenient`), set with `--preset` or with `preset` in the file.
4. **The built-in defaults** below.

Each command has its own tables: `[input]` for `input check`, `[labels]` and `[agreement]` for `agreement`, `[labels]` and `[labels_needed]` for `labels-needed`, `[position_bias]` for `position-bias`. In `pyproject.toml` they are `[tool.judgeproof.input]` and so on. Every command rejects a table name it doesn't know, but checks the keys only of the tables it reads, so a typo in `[agreement]` never fails `input check`.

```toml
# judgeproof.toml
[input]
preset = "default"
ignore_fields = ["timestamp"]
redaction_markers = ["[REDACTED]"]
number_tolerance = 0.005
```

**An unknown setting is an error** (exit code 2), and the message names the closest valid setting. A typo such as `pass_level` would otherwise be ignored and the check would run with settings you didn't mean. The same goes for a value of the wrong type, an unknown preset, an unknown level, part or extractor name, and a settings file that isn't valid TOML.

The JSON report (`--json report.json`) lists every setting in effect, including the preset, so a CI log shows exactly what was checked.

## Levels

Every line of the check gets one of these levels:

| Level | Meaning |
|---|---|
| `VERIFIED` | A parser extracted it and it matches exactly |
| `FOUND_IN_TEXT` | Only the text-search fallback found it, or a parser found it in a part of the request the model may not read (see [What judgeproof reads](#what-judgeproof-reads)) |
| `CHANGED` | It's there but different. The detail names the argument or field and the old and new value, or says the result is linked to the wrong call |
| `CUT` | A tool result the judge got only part of. `coverage` is the share it got |
| `MISSING` | Not there |

`pass_levels` decides which levels count as a pass. Setting `min_result_coverage` below 1.0 adds `CUT` to the passing levels (the report's `settings.pass_levels` then shows it), and a cut result passes when the judge got at least that share of it.

One case passes without being in `pass_levels`: a value replaced by one of your `redaction_markers` is `CHANGED` with reason `redacted`, and passes. It is `CHANGED`, not `VERIFIED`, because the judge never saw the value; it passes because you said the judge doesn't need it.

**Steps** are the 0-based index of the message in the run's message list, as in 0.1.x: "step 2" is `messages[2]`, the third message. A top-level Anthropic `system` is not a message. Calls in one message share its step.

### Reasons

Each line in the JSON report also has a `reason`, a short code for scripts. `VERIFIED` and `FOUND_IN_TEXT` lines have `null`; every other line has one of these:

| Level | Reason | Meaning |
|---|---|---|
| `CHANGED` | `field_changed` | an argument, a field of a JSON result, or a line of a text result has a different value |
| `CHANGED` | `field_removed` | a field of a JSON result (or of an object argument) is missing |
| `CHANGED` | `wrong_call` | the result is shown as the result of a different call |
| `CHANGED` | `redacted` | a value was replaced by one of your `redaction_markers` (passes) |
| `CHANGED` | `out_of_order` | the `order` line: steps are shown out of order |
| `CUT` | `truncated` | the judge got only the start of the result, or of a string inside it |
| `MISSING` | `arg_missing` | an argument that isn't there: its call is missing, or the call is shown without it |
| `MISSING` | `not_found` | nothing of it reached the judge (a value that appears only in the user message is `not_found` too) |
| `MISSING` | `prose_only` | *hint:* the tool is only named in prose ("the agent should use lookup_order") |
| `MISSING` | `tool_list_only` | *hint:* the tool is only in a list of available tools, not shown as a call |
| `MISSING` | `reply_only` | *hint:* the result's values reach the judge only inside the agent's final reply |
| `MISSING` | `template_only` | with the canary check (experimental): found only in the eval's own text (a rubric, an example, a reference trajectory); `template_found_in` says where |

The three marked *hint* are judgeproof's best guess at where the content went; the level is certain, the hint is not. The terminal says the hint in words, for example `MISSING (reply_only) [hint: its values appear only in the agent's final reply]`. Use `level` and `reason` in scripts. The `detail` text is for people and may change. The report's format is published as [`report.schema.json`](https://github.com/woqsi/judgeproof/blob/main/src/judgeproof/report.schema.json).

### Counts

The terminal's last line, "N of M found by text search only", counts the **required** checks that passed with `FOUND_IN_TEXT`, out of all required checks. The JSON report's `summary.by_level` counts **all** items by level, including parts you don't require (`required: false`), so the two numbers can differ.

When `text` is left out of `extractors`, nothing found by text search counts, including a JSON result shown as YAML or a table inside a labelled block: it is not found.

### Coverage

`coverage` is set on every result line. It is the share of the run's result that the judge saw:

| Result | How it's measured | Example (the five-tool run) |
|---|---|---|
| Text, cut | characters of the run's own text, from the start | the help-center article is 9,892 characters; the judge got the first 4,946: **0.50** |
| JSON, a field changed or removed (`CHANGED`) | characters of the values (leaves), under their own keys | the order lookup's values total 88 characters; `status` changed from `delayed` (7): 81 / 88 = **0.92** |
| JSON, cut so it no longer parses (`CUT`) | characters of the JSON with whitespace outside strings removed, from the start | the lookup is 195 such characters; the judge got the first 104 raw characters, which are 97 of them, then `[truncated]`: **0.50** |
| JSON, a string inside it cut (`CUT`) | the same 195 characters, minus what the cut string lost | `last_scan` (32 characters) shown as `Weather hold...` (12 characters, the `...` doesn't count): 1 − 20 / 195 = **0.90** |

`VERIFIED` and `FOUND_IN_TEXT` results have coverage 1.0, `MISSING` 0.0. A `CHANGED` text result whose start is shown (see below) has the share of its characters up to the first difference. A `CUT` line's detail lists the fields the judge lost. One limit in 0.2.0: when a cut breaks JSON that holds several calls (a DeepEval `tools_called` list), the other calls in it can't be parsed either and drop to `FOUND_IN_TEXT`; their detail says so. Under `strict` they then fail.

### When the start of a result counts as cut

A result (or a string inside a JSON result) that the judge got only the start of is `CUT` when:

- the cut is marked: the shown part ends with `...`, `…`, `[truncated]`, `[cut ...]` or `(truncated)`; or
- with no marker, **all four** of these hold: it's a result, not an argument; the run's value is at least 256 characters; at least 16 characters are hidden; and nothing of the result is shown after the cut point.

Otherwise it is `CHANGED` with reason `field_changed`. Why: a tool that truncates long output stops there, often with a marker; a short value or one missing only its last few characters (a tracking number missing a digit, `LDC-2291` shown as `LDC-229`) is a different value, and calling it a cut would let it pass under `lenient`. The rule uses length, not whitespace, so a cut base64 string or text in a language without spaces is treated the same as English text. An argument is never cut: a shorter argument is a different argument.

### User message and reply

The user message and the final reply are `VERIFIED` when they reach the judge as a field of their own:

- a whole string of parsed structure: a JSON string value, or a message of a structured request; or
- a whole line (or lines) right after one of these labels, on the same line or alone on the line before, when the message is at least 20 characters:

| Label | Seen in |
|---|---|
| `[BEGIN TASK]`, `[BEGIN SUBMISSION]` (with an optional code, `[BEGIN TASK (d6058e65)]`) | Inspect |
| `User:`, `Assistant:` (with an optional code, `User (d6058e65):`) | Inspect, Phoenix |
| `input:`, `response:` | DeepEval |
| `GOAL:`, `FINAL RESULT:` | Opik |
| `<input>`, `<output>` | Phoenix, promptfoo |
| `Question:`, `Answer:` | common rubric templates |

Case is ignored. `found_in.path` names the label. Anywhere else, the message is `FOUND_IN_TEXT`. Why a closed list: a parser rule has to say what it reads, and a label outside it may be part of the judge's own instructions. Why 20 characters: a short message ("Hi", "Yes, please") is a whole line in too many places, few-shot examples included.

**When the message isn't found as written**, the line still says `MISSING (not_found)`, and the detail says where it stops matching, so you can tell a trimmed or templated message from a rewritten one:

- `not found as written; it matches for 65 characters, then differs. run: "…hasn't shown up…"  judge: "…Xasn't shown up…"`, when the first 24 characters or more of the message are in the judge's request;
- `not found as written; the last 125 characters match; before that it differs. run: "Hi, my…"  judge: "…Hi, mX…"`, when only the end matches (a change in the first 24 characters);
- `not found in a parsed field; it appears only as plain text, which this preset doesn't count`, when the whole message is there but the settings leave out the `text` extractor (`--preset strict`): there's nothing to diff;
- plain `not found` when nothing of at least 24 characters matches, or the message is shorter than that.

The snippets are up to 40 characters from each side, from the text as compared (whitespace collapsed, one level of JSON escaping undone, case-folded when `case_sensitive = false`), written as JSON strings. judgeproof looks first in the request's messages with the same role (the user's messages, or the last assistant message for the reply), then in the whole request; the longest match wins, then the first occurrence. Why 24: about four words, long enough that a chance match is unlikely and short enough to survive a change near either end.

### Copies of the user message and reply

The user's message and the agent's reply are neither a tool call, an argument nor a result. When the text search finds a value, it checks whether the value sits inside a copy of the user message or the reply; if it does, the find doesn't count. So a reply quoted mid-sentence ("The agent wrote \"status: delivered, days_since: 45\"") can't stand in for the tool result, and an order id typed by the user can't stand in for the call's argument. If any value of a result is found only inside such a copy, the whole result is `MISSING`: the copy explains the rest of it too.

What counts as a copy: a value is inside a copy, wherever it is, when the letters and digits around the value go on matching the same message (punctuation and spacing aside) for at least **20 more characters**, or up to the message's start or end, or when the value is the whole message as written and the message is at least 20 characters (a user who typed only `4411` doesn't hide every `4411` in the request). The characters are counted around the value itself, so its key ("order_id: ") counts toward the copy. Why 20: a real quote runs on well past a value, while a few characters a result happens to share with the reply ("4411" on the line before "status") are not a copy. Why letters and digits only: a copy with other punctuation ("delivered; days_since: 45" for "delivered, days_since: 45") is still a copy.

Known limit: an agent that pastes its tool output into its reply, with the judge shown that output as plain text, has the output taken for a copy of the reply, and the result reads `MISSING` (a false fail, the safe direction). A parsed block (`Observation:`, `Tool (name):`, JSON) is not affected.

A value that only happens to equal a few words of the reply, with different text around it, still counts. A reply that was reworded, not copied, can't be told apart from the trajectory; see "What it can't do" in the README.

### Order

The `order` line appears when the judge was shown steps out of order. Calls inside one assistant step (parallel calls) may come in any order, and so may the results answering them. A result must still sit with its own call: swapped results of two parallel calls are `CHANGED` with reason `wrong_call`. Result blocks without a tool name or id (`Observation:`, `<tool_result>`) are linked to the calls shown before them by position: one block per call, in order. When one block holds several JSON results and nothing else, they are parsed one by one and linked by position too, so a swap is `wrong_call`. When one block holds text results (Phoenix puts a JSON result and a text article in one `<tool_result>`), it can't be split reliably, so the link is unknown: the results are found in the block, and a swap there shows only as `out_of_order`. When the prompt shows the run twice (DeepEval's trace lists the calls under `tools_called` and again under `children`), judgeproof matches every event in one copy and judges order there.

### Short values

A value shorter than `text_min_value_length`, in a call that only the text search found, can't be checked reliably: a `1` turns up almost anywhere. Such a value is not checked. It is listed in the report's top-level `skipped` list (label, value, why), counted in `summary.skipped`, and the terminal prints "not checked: N short values". Everywhere else short values are checked:

- the call is `MISSING`: its arguments are `MISSING` too, reason `arg_missing`;
- the call was parsed: each argument is compared exactly; a missing one is `MISSING` (`arg_missing`), a different one `CHANGED`.

Under `strict` the text search is off, so nothing is ever skipped.

### Blank steps

The `blank_step` line flags an assistant step that only made tool calls, none of which reached the judge. It is checked only when `names` is required. Note that a call found anywhere counts as reaching the judge, including an example of the same call in a rubric or few-shot block, so such an example also hides the blank-step line for that step.

### Parts you don't require

Parts left out of `require` are still in the report's items, with `"required": false` and `"passed": true`, and counted in `summary.not_required`, so a script can tell "not required" from "not there". The terminal hides them behind one "not required: ..." line. The `blank_step` line is checked only when `names` is required, and `order` only when `names` or `results` is.

## Presets

| Preset | What it changes | Use it when |
|---|---|---|
| `default` | nothing: the built-in defaults | most pipelines |
| `strict` | `pass_levels = ["VERIFIED"]`, `extractors` without `text` | you want a pass only where judgeproof parsed the call or result and it matched exactly |
| `lenient` | `pass_levels = ["VERIFIED", "FOUND_IN_TEXT", "CUT"]`, `min_result_coverage = 0.5` | your eval tool cuts long tool results on purpose and the first half is what matters |

A setting in the file or on the command line overrides the preset's value. For example, `preset = "lenient"` with `min_result_coverage = 0.8` passes a cut result only if the judge got at least 80% of it. `strict` with `min_result_coverage` below 1.0 is an error: strict passes `VERIFIED` only.

## Every setting

| Setting | Type | Default | Why this default |
|---|---|---|---|
| `preset` | string | `"default"` | The defaults below are the ones the five-tool captures were checked with; the other presets are deliberate choices to be stricter or looser. |
| `require` | list of `user`, `names`, `args`, `results`, `reply` | all five | A judge grading an agent run usually needs all of it. Drop a part only when your criterion doesn't use it (a tool-selection judge needs no results). |
| `pass_levels` | list of levels | `["VERIFIED", "FOUND_IN_TEXT"]` | Both mean the content reached the judge in full. `FOUND_IN_TEXT` is less certain than `VERIFIED` but still evidence; use `strict` if it isn't enough for you. `CHANGED`, `CUT` and `MISSING` mean the judge saw something other than what happened. |
| `min_result_coverage` | number from 0 to 1 | `1.0` | A judge that got part of a result may miss the part that decides the grade (in the five-tool run, the store-credit rule is at the end of a 9,900-character article). So by default a result must arrive whole. Below 1.0 it adds `CUT` to the passing levels, and a cut result passes when the judge got at least that share, as in 0.1.x. It can't be combined with `strict`, and a settings file can't set it next to a `pass_levels` that leaves out `CUT` (both are errors, so the setting never does nothing). |
| `number_tolerance` | number, 0 or more | `0.0` | A changed number is usually a real change (an amount, a count). It applies to JSON numbers only. `45`, `45.0` and `"45"` always match, and float rounding (1e-9 relative) is ignored when one side is a float. Two strings always compare as strings, and only a plainly written numeral matches a number: `"00123"` never equals `123`, so ids and ZIP codes keep their leading zeros. |
| `case_sensitive` | true or false | `true` | Case can carry meaning (`HP-48213` vs `hp-48213`, `Delayed` vs `delayed` in a status field), so a change in case is reported unless you say otherwise. It applies to values only: tool names always have to match exactly. |
| `ignore_fields` | list of strings | `[]` | Every field is checked unless you name it. Use it for values that legitimately differ between the run and the judge's copy, such as `timestamp`. A name matches that field or argument at any depth and for every tool; dotted paths are not supported in 0.2.0. **Careful with short, common names:** `ignore_fields = ["id"]` skips every `id` anywhere, including order ids the judge needs. Ignored arguments get no line in the report. |
| `redaction_markers` | list of strings | `[]` | A value the judge never saw is a change, even when it was hidden on purpose. List your markers (for example `"[REDACTED]"`) if your pipeline redacts and the judge doesn't need those values: a single value replaced by a marker is then `CHANGED` with reason `redacted`, and passes. The whole value has to be the marker (a partial mask such as `HP-****` is still a change), and only single values count: a whole result or arguments object replaced by a marker fails. An empty marker is an error. |
| `extractors` | list of `native`, `json`, `call_syntax`, `labelled`, `text` | all five | Each one reads a format real eval tools use (see below). `text` is the text-search fallback for renderings no parser can read (YAML, Markdown tables, `key=value`, prose); leave it out (as `strict` does) if only parsed matches should count. |
| `text_min_value_length` | whole number, 0 or more | `3` | Values such as `1` or `en` appear in almost any prompt by chance, so the text search doesn't look for a value shorter than this on its own (a list item, a line of text, or an argument of a call only the text search found; see [Short values](#short-values)). Length is measured as the value is written in the run's JSON: `true` is 4, `1.0` is 3, the string `"en"` is 2. Values next to their key in a result are always searched. |
| `run_format` | `auto`, `openai_chat` or `anthropic_messages` | `"auto"` | The format is detected from the run's content blocks (`tool_use` / `tool_result` mean Anthropic), which is right for every run we've seen. If a format (detected or set) reads no tool calls from a run that has tool messages or blocks, that's an error (exit 2) naming the format that fits, so a wrong format can never pass by finding nothing to check. A run with no tool calls at all is fine. Whatever the format, a run with no events, or with tool data the reader can't read in full (another format's items or blocks, an entry whose role it doesn't read, a call with no name, arguments under `arguments`, `args`, `input` or `parameters` when that isn't the format's own key, a result under `output`, `result` or `text` instead of `content`), is an error that names the entries. `system` / `developer` messages without tool data, and non-tool blocks, are skipped. Calls to Anthropic-hosted tools (web search, code execution) are listed in a warning and in the report's `warnings`, and not checked. |

Flags that set the same things: `--require user,names,args` sets `require`, `--min-result-coverage 0.8` sets `min_result_coverage`, `--run-format anthropic_messages` sets `run_format`, `--preset strict` sets `preset`.

## The canary check (experimental)

`input check --canary-run run.canary.json --canary-packet canary.json` tells the agent's trajectory from your eval's own text (a rubric, a few-shot example, a reference trajectory). How to set it up is in the README, section 3. What it does:

- **The canary run** (`judgeproof input canary --run run.json --out run.canary.json [--seed N] [--map map.json]`) is a copy of your run with every value changed, with one consistent map for the whole file: the order id gets the same replacement in the user's message, the call, the result and the reply, and in any field your harness reads (`parts`, say). Keys, tool names, ids, roles, the system prompt and the `tools` definitions stay. Dates and emails stay valid, an argument with an `enum` in the run's tool definitions gets another member (a one-member enum is kept), booleans flip. The file records a hash of the parsed run; if `run.json` changes, make a new canary. It never writes over `--run`, and it replaces an existing `--out` only if that file is a canary of the same run; `--force` replaces any other file (still never `--run`).
- **An item counts** when (1) the canary's own values are found in a canary request, so the trajectory renders it, and (2) a real request shows it more times, of some kind (a parsed call or block, a text find), than any canary request shows the run's *real* values. Those real-value finds in the canary request are the **template copies**: that request never had those values, so they come from your eval's own text. The canary item's own position is never a template copy (a value the canary can't change, like `""`, is found at the same place in both).
- **Calls are decided as a whole**, and their arguments follow: a default written in the rubric (`max_results=1`) doesn't touch a call that is correctly shown.
- **Several canary requests** (retries, several captures) are allowed, in any order. Copies are counted per request, not added up.
- **Not decided:** an item whose canary values the real request already contains, or whose values the canary couldn't change, keeps its normal result and is counted in `summary.template.undecidable`. A call shown by name only, without arguments, can't be told apart, because tool names never change: it is `template_only`.

The report adds `run.template` (the canary run), `summary.template` (`packets`, `template_only`, `undecidable`) and, on each item, `template_found_in`: where the real value was found in a canary request. Without the two flags nothing changes, and the last terminal line says the canary check didn't run.

## What judgeproof reads

In a JSON request body judgeproof reads every object and every string, except the judge's own configuration:
`model`, `temperature`, `seed`, `stream`, `n`, `top_p`, `max_tokens`, `response_format`, `tools`, `tool_choice`, `stop`, `logprobs`, `metadata`, `generationConfig` and `safetySettings`. So a body judgeproof has no special reader for (OpenAI Responses, Gemini, a custom one) still goes through every layer, and `found_in.path` gives the JSON path.

Only some fields are the model's prompt: `messages`, `input`, `contents`, `system`, `systemInstruction`, `system_instruction`, `instructions` and `prompt`. A field outside them (`reference`, `expected_output`, `payload.text` in a custom body) is sent to the API, but the model may never read it. Anything found there is at most `FOUND_IN_TEXT`, so it fails under `strict`, and the detail says which field it was in. Reading custom fields as prompt fields is planned for a later release. Until then, if your judge request is a custom JSON body with the prompt in a field of your own, save the rendered prompt as a `.txt` file and pass that: a `.txt` packet is read as the whole prompt.

## Extractors

judgeproof reads the judge's request in layers. Each line of the report says which one found it (`found_in.extractor` in the JSON report).

| Extractor | What it reads | Seen in |
|---|---|---|
| `native` | tool calls sent as structured messages: OpenAI `tool_calls` and `tool` messages, Anthropic `tool_use` / `tool_result`, Gemini `functionCall` / `functionResponse`, OpenAI Responses `function_call` items | custom judges |
| `json` | JSON pasted into the prompt, including JSON inside a JSON string and Python dict reprs, and calls written as plain objects (a name plus argument values) anywhere in the request. A tool *definition* (a name next to a parameter schema) is not counted as a call | DeepEval, promptfoo, Opik with a JSON solution |
| `call_syntax` | calls written as code, `lookup_order(order_id='HP-48213')`, read with Python's own parser | Inspect, Opik (`Action: ...`), Phoenix (`<tool_call>`) |
| `labelled` | result blocks after `Observation:`, `Tool (name):`, `Tool result:` or inside `<tool_result>` tags, linked to the call before them; also a user message or reply that stands as a field of its own after a label from the list above | Inspect, Opik, Phoenix |
| `text` | the 0.1.2 text search, run only on text no other layer read. Its finds are `FOUND_IN_TEXT`, never `VERIFIED` | anything else |

## agreement

`judgeproof agreement labels.csv` reads two tables: `[labels]` (what your CSV looks like and what counts as the same label) and `[agreement]` (statistics and gates). Precedence: **flag > file > built-in default.** There are no presets for `agreement`: we have no evidence for what "strict" would mean here, and a `preset` key in these tables is an error.

```toml
# judgeproof.toml
[labels]
human_cols = ["ann_1", "ann_2"]          # one column per labeler
case_sensitive = false
aliases = {pass = ["ok", "good"], fail = ["bad"]}

[agreement]
min_kappa = 0.6
min_recall = {fail = 0.8}
```

With that file, a plain `judgeproof agreement labels.csv` applies both gates. A flag overrides the file (`--min-kappa 0.5`), and `--min-recall` / `--min-precision` given on the command line merge with the file's tables by label: the flag wins for the same label, the file's other labels stay.

### Three CSV shapes

An *item* is a distinct id. It has one judge label and one or more human labels. Every (item, human label) is one judge-vs-human pair: `n_rows` counts pairs, `n_ids` counts items, and the bootstrap resamples items.

| Shape | How | Example |
|---|---|---|
| single | one `human` column (0.2.0) | `id,human,judge` |
| wide | one column per labeler: `--human-col ann_1 --human-col ann_2`, or `human_cols`. A blank cell means that labeler didn't label the item. Ids must be unique | `id,ann_1,ann_2,ann_3,judge` |
| long | one row per (item, labeler), the id repeated, the judge label repeated on each row. `--rater-col` names the labeler column | `id,rater,human,judge` |

- A blank or whitespace-only cell is missing. Nothing else is, unless you list it in `missing_values`: `NA`, `nan` and `none` can be real classes. A label that looks like a missing marker gets a warning.
- A row with no judge label, or no human label at all, is skipped and counted (`dataset.skipped`, in input rows).
- **Long format without `--rater-col`** warns when ids repeat: a duplicated row would look like two labelers who agree. **With `--rater-col`**, the same (id, rater) twice is an error (exit 2).
- A repeated id whose rows give different judge labels gets a warning naming the ids.
- Ids that differ only by spaces, Unicode form or invisible characters (`a` and `a `) get a warning. They are never merged: ids aren't stripped, as in 0.2.0.
- A row with an empty id is an error (exit 2).
- Files saved by Excel as "CSV UTF-8" (with a byte-order mark) are read correctly.

### How labels are matched

For every label in every column, and for every label a setting names (`--min-recall`, `--min-precision`, `label_order`):

1. Outer whitespace is stripped. Inner whitespace is left alone.
2. If `case_sensitive = false`, the label is case-folded.
3. Spellings in `missing_values` become blank.
4. The alias table maps a spelling to its canonical label. The canonical name also counts as a spelling of itself.

With `case_sensitive = false` and no alias, the label is shown in the spelling your *human* labelers used most (ties go to the first in plain code-point order), so a judge that changes its capitalisation can't rename a label.

Labels are never merged any other way. Look-alikes only warn, so 0.2.0 results don't change: labels that differ only by case, by spaces inside the label, by Unicode form (NFKC) or by invisible characters (such as U+200B), and numbers that are the same (`4` and `4.0`). Errors (exit 2): one spelling under two canonical labels, a canonical label listed as a spelling of another, an empty spelling, two canonical labels that are the same once case is ignored, a spelling that is also a missing value.

### Weighted kappa

For ordered labels such as 1–5 scores, `--weights linear` or `quadratic` adds weighted kappa next to the unweighted one, so a 4-vs-5 miss costs less than a 1-vs-5 miss. Chance agreement uses each side's own label mix (Cohen's definition). With two labels it equals unweighted kappa.

- **Where a label sits on the scale:** with `label_order` (or `--label-order 1,2,3,4,5`), its position in that list, lowest first. Every listed label counts, even one nobody used. Without `label_order`, if every label is a number (plain ASCII decimals such as `3` or `-1.5`; not `1e0`, `nan` or `1_0`), the number itself, so 3-vs-5 is two apart on a 1–10 scale even when nobody gave a 4. Otherwise, exit 2.
- A label in the data that isn't in `label_order` is an error that names the column (`judge column: 'ERROR' on 3 item(s)`). With weights on, two labels that are the same number are an error.
- **Which weights:** quadratic for 4 or more ordered levels: it is the usual choice for ordinal scores, and asymptotically equivalent to an intraclass correlation. Linear when a 2-point miss should cost exactly twice a 1-point miss.
- **Small sets with weighted kappa near 1:** with fewer than 200 items and weighted kappa above 0.8, the lower end of its CI is optimistic. In our simulation (1–5 scores, quadratic weights, true weighted kappa 0.859), it sat above the true value 7.25% of the time at 100 items instead of 2.5%, and 4.0% at 500 items; with linear weights, at most 4.65% at 100–499 items and 3.2% at 500 and up. The tool warns in that case; `ci95` is not changed. A better interval for this case (BCa) is planned for 0.4.0.
- `--min-weighted-kappa` is a separate gate from `--min-kappa` on purpose: weighted kappa is usually higher on ordinal data, so reusing `min_kappa` would loosen your gate the day you turned weights on.

### Is the judge as good as your labelers?

A fixed bar such as `--min-kappa 0.6` has no reason behind it. "As good as your own labelers" does, and it needs some items labeled by two or more people. Give them as wide or long format (with `--rater-col`), and the report adds a **human baseline**:

```
human baseline (300 items with 2+ human labels, nominal alpha):
  humans with each other: alpha 0.420  (95% CI 0.369 to 0.470), agreement 53.6%
  judge with the humans:  alpha 0.391  (95% CI 0.340 to 0.444), agreement 51.4%
  difference (judge - humans): -0.028  (95% CI -0.085 to +0.030)
```

- **Both sides use Krippendorff's alpha, on the same items** (those with 2+ human labels), so item difficulty cancels. *Humans with each other*: each item is one unit holding its human labels. *Judge with the humans*: each (item, human label) is a unit of two values, the judge's and the human's. Alpha handles any number of labelers and missing labels, and uses the same chance correction on both sides. (Cohen's kappa, the headline number, uses each side's own label mix; a group of labelers has no "first" and "second", so mixing the two would compare different chance corrections.)
- The distance follows `weights`: nominal (0/1) with `none`; with `quadratic`, the squared distance between positions (Krippendorff's "interval" metric on positions); with `linear`, the plain distance. Linear alpha is not Krippendorff's "ordinal" alpha, which is a different thing.
- **`--within-humans X` fails unless the lower end of the difference's CI is at least −X**: it passes only when the interval rules out a judge more than X below your labelers. A point-estimate gate would pass a judge on 20 shared items. It also fails when there are **fewer than 100 items with 2+ human labels** (the same 100 as the wide-CI warning; below it the lower end is too often too high), and when more than (1 − confidence)/2 of the resamples are undefined (alpha needs two different labels in a resample), because the CI end itself is then undefined.
- The agreement shares printed next to each alpha are Krippendorff's observed agreement: the matching share of the coincidence matrix, where an item with m labels counts each of its pairs with weight 1/(m − 1), the same weighting alpha uses. They are for reading only; no gate uses them.
- The interval resamples the same items, with the same draws, as the kappa CI, so it is paired with the headline numbers. In our simulation (17 setups), the CI's lower end sat above the true difference up to about 5.5% of the time (about 1 time in 18) at 100–499 items, and about 4% at 500 and up, where a perfect interval would give 2.5% (1 time in 40).
- **Warnings:** human-human alpha below 0.667 ("your labelers disagree with each other; fix the labeling guide before trusting any judge number"; 0.667 and 0.800 are Krippendorff's conventions, not derived limits); fewer than 100 double-labeled items; and judge-human agreement on the double-labeled items vs the rest when their CIs don't overlap ("your double-labeled items may not be a random sample", for example when only disagreements went to a second labeler). That comparison runs only when there are at least 30 single-labeled items (a handful of items can't show the sample is biased), and each group's interval is the wider of the bootstrap and the Wilson interval on its items, so a group where every label agrees still gets a real interval rather than a single point.
- **No baseline** (`human_baseline: null`) in single format, in long format without `--rater-col` (a duplicated row would look like two labelers who agree), or when an item's rows give different judge labels. `--within-humans` is then an error (exit 2) that says which.

### The regression gate

Save a report on `main`, then compare each change against it:

```bash
judgeproof agreement labels.csv --json base.json                      # on main
judgeproof agreement labels.csv --baseline base.json \
    --max-kappa-drop 0.05 --max-recall-drop 0.10                      # on the PR
```

It fails (exit 1) when kappa dropped by more than `max_kappa_drop`, or when the recall of a label with 10 or more human labels in both reports dropped by more than `max_recall_drop`. Weighted kappa is compared too when weights are on.

- **It compares point estimates on the same human labels.** With the same humans, the two numbers differ only by what the judge changed, so bootstrap noise isn't part of the difference, and the result doesn't depend on `confidence`, `reps` or `seed`. Both reports' 95% CIs are printed next to the drop.
- **Same human labels is checked.** The report carries a fingerprint of the human labels (SHA-256 of one JSON line `[id, sorted labels]` per item). If it differs, or if `aliases`, `case_sensitive`, `missing_values`, `label_order` or `weights` differ, that's exit 2: adding `unsure -> pass` to the aliases would otherwise lift the judge's score on the "same" data. `--baseline-data any` turns these checks off, and the gate line says so. Weights must always match.
- **A judge that goes blank fails, whatever `baseline_data` says.** Dropping the hard items would otherwise raise kappa, so the `baseline_items` check fails when this run analyses fewer judge-vs-human pairs than the baseline did, or when any pair the baseline analysed has no judge label now: "N judge-vs-human pair(s) the baseline analysed have no judge label now". It knows *which* pairs, because the report lists the pairs the judge left blank (`dataset.judge_blank`, as `[id, labeler]`, where the labeler is the rater, or the human column in single and wide format). A baseline made by an older build has no such list; then only the number of pairs is compared, with a warning. So a judge that is blank on different items than before, or only on the rows of an item it got wrong, fails too.
- A baseline label with 10 or more human labels that is missing now fails. A baseline whose kappa is undefined is skipped with a warning; an undefined kappa now fails.
- Reports from 0.2.0 have no fingerprint; they are accepted only with `--baseline-data any`. A report with a newer `schema_version` is refused: regenerate it with this version.

**There is no default margin, and `--baseline` needs at least one.** A judge run at a temperature above 0 changes some labels from run to run, and that noise shrinks with the number of items, so no single margin fits every size. Our simulation of two runs of the *same* judge (no real change), binary labels:

| Labels that change between runs | chance a 0.05 kappa margin fails, 100 items | 200 items | 500 items |
|---|---|---|---|
| 1% (temperature 0) | 1–5% | 0–1% | 0% |
| 2.5% | 6–10% | 2–5% | under 1% |
| 5% | 14–17% | 7–10% | 1–2% |
| 10% | 21–23% | 15% | 4–6% |

A 0.10 recall margin stays quiet (2.5% of runs or fewer up to 5% label changes). So: run the judge at temperature 0 if you can; `--max-kappa-drop 0.05 --max-recall-drop 0.10` is a reasonable start at 200 items or more; with fewer items, use a bigger kappa margin or label more.

### Every agreement setting

`[labels]`

| Setting | Type | Default | Flag | Why this default |
|---|---|---|---|---|
| `id_col` | string | `"id"` | `--id-col` | The 0.2.0 default, and the column name in our examples. |
| `human_cols` | list of strings | `["human"]` | `--human-col` (repeat it) | The 0.2.0 default. One column means the single shape; two or more mean wide. |
| `judge_col` | string | `"judge"` | `--judge-col` | The 0.2.0 default. |
| `rater_col` | string | unset | `--rater-col` | Off, so a 0.2.0 file reads exactly as before. Turn it on for long format to catch duplicate rows. |
| `case_sensitive` | true or false | `true` | `--ignore-case` / `--no-ignore-case` | 0.2.0 kept case, and so does `input check`. We warn on case collisions instead of changing your results silently. |
| `aliases` | table: canonical label = list of spellings | `{}` | file only | We can't guess your synonyms (is `true` a `pass`?). |
| `label_order` | list of strings | unset | `--label-order a,b,c` | The data can't tell us that `bad < ok < good`. Only needed for weights, or numeric labels do it for you. |
| `missing_values` | list of strings | `[]` | file only | 0.2.0 treated only a blank cell as missing, and `N/A` can be a real class. |

`[agreement]`

| Setting | Type | Default | Flag | Why this default |
|---|---|---|---|---|
| `confidence` | number, 0.5 to 1 | `0.95` | `--confidence` | The convention in every statistics package, and 0.2.0's fixed level. 0.90 for small pilots, 0.99 for stricter gates. `ci95` is always the 95% interval; `ci` is at this level. Write a share: `95` is an error that says to write `0.95`. |
| `reps` | whole number | `2000` | `--reps` | The 0.2.0 value. Measured on the MT-Bench data over 20 seeds: at 2,000 the kappa CI's lower end moves by 0.004–0.009 between the extreme seeds (about ±0.002 typically), against 0.012–0.024 at 400 and 0.005 at 4,000. The seed is fixed, so a CI run never flaps; reps only decide how close the printed end is to the one you'd get with infinite resamples. Fewer than 50 resamples in each tail (`reps × (1 − confidence) / 2`) warns; fewer than 10 is an error, because the "lower bound" would just be the most extreme draw. |
| `seed` | whole number, 0 or more | `0` | `--seed` | The 0.2.0 value. The same input gives a byte-identical report, so a CI gate doesn't flap. |
| `weights` | `none`, `linear` or `quadratic` | `"none"` | `--weights` | Most judge CSVs are pass/fail, where weights change nothing, and 0.2.0 had none. |
| `min_kappa` | number, −1 to 1 | unset | `--min-kappa` | **No gate has a default threshold.** The right bar depends on what a wrong judge costs you. A gate exists only when you set it. The gate reads the lower end of the CI at `confidence`. With only a few items and no disagreements, kappa's CI collapses to a point and the gate can pass, so set `min_items = 200` (`--min-items 200`) next to it: 200 items gives a CI about ±0.09 wide for balanced labels. |
| `min_weighted_kappa` | number, −1 to 1 | unset | `--min-weighted-kappa` | As above. Needs `weights`. |
| `min_recall` | table: label = share | `{}` | `--min-recall LABEL=R` | As above. A share, 0 to 1. |
| `min_precision` | table: label = share | `{}` | `--min-precision LABEL=P` | As above; catches a judge that over-flags a label. |
| `min_items` | whole number, 1 or more | unset | `--min-items` | As above. Counts items analysed, not rows, because the CI's width depends on items. Use it with `min_kappa`: with only a few items and no disagreements, kappa's CI collapses to a point and the kappa gate can pass. 200 items gives a CI about ±0.09 wide for balanced labels (the `labels-needed` table: a width of 0.18 at 200). |
| `within_humans` | number, 0 or more | unset | `--within-humans` | As above. Needs 100 or more items with 2+ human labels (see [the human baseline](#is-the-judge-as-good-as-your-labelers)). A docs example is `0.1`, about the half-width of a kappa CI at 200 items. |
| `gate_basis` | `point` or `lower` | `"point"` | `--gate-basis` | `point` keeps 0.2.0's recall gate, so no existing pass turns into a fail. `lower` gates recall and precision on the lower end of their CI, like the kappa gates; use it when a label has few examples and the point estimate could pass on luck. How that CI is made: [below](#recall-and-precision-intervals). |
| `baseline` | path | unset | `--baseline` | Off. |
| `max_kappa_drop` | number, 0 or more | unset | `--max-kappa-drop` | No default: see the table above. |
| `max_recall_drop` | number, 0 or more | unset | `--max-recall-drop` | No default, as above. |
| `baseline_data` | `same` or `any` | `"same"` | `--baseline-data` | Numbers from different human labels aren't comparable; comparing them is how a regression hides. `any` is an explicit opt-out. |

**Errors are exit 2:** an unknown setting or table (the message names the closest one), a wrong type or range (a TOML `true` is not a number), a threshold that isn't a number or is outside its range (`fail=80` is an error: write `0.8`), a negative seed.

### The JSON report

`--json report.json` writes `schema_version` `"1"`, published as [`agreement.schema.json`](https://github.com/woqsi/judgeproof/blob/main/src/judgeproof/agreement.schema.json): `settings` (every setting in effect), `dataset` (shape, counts, `label_order`, `fingerprint`), `all` (the all-rows report), `groups` (one report per `--group` value), `gate` (`failures`, and `checks` with kind, label, basis, confidence, threshold, value and passed) and `baseline`.

- **What a lower bound costs.** The kappa, weighted-kappa and `--within-humans` gates read the lower end of a CI, and so do recall and precision with `--gate-basis lower`; baseline drops compare point estimates. At about 100 items it sits above the true value somewhat more often than the nominal 1 time in 40: in our simulation, up to 5.75% (about 1 time in 17) for kappa at 100–499 items and 4.5% at 500 and up; for weighted kappa near 1, 7.25% at 100 items (the tool warns).
- An undefined number (a value or either CI end) is `null`, never `NaN`; the report's `warnings` say why.
- **Every interval** (agreement, kappa, weighted kappa, precision, recall, the alphas) leaves out resamples where the number is undefined (kappa is undefined when a resample has a single label on both sides; recall when it has none of the label), unless there are more of them than the lower tail holds, (1 − confidence)/2 of the resamples. Then the interval is `null`, and a gate on it fails: the end of the tail would otherwise be read off the lucky resamples. On 20 items with a single `fail`, kappa's 95% CI is `null` (36% of the resamples have no `fail`), not the `[1.0, 1.0]` 0.2.0 printed.
- <a id="recall-and-precision-intervals"></a>**Recall and precision intervals** (`recall_ci`, `precision_ci`) are the wider of two intervals, end by end: the item bootstrap, and the **Wilson score interval** on the label's own count (for recall, the judge's hits out of the human labels of that label; the normal quantile at `confidence`). Why: the percentile bootstrap of a proportion near 1 piles up at 1.0, so for a rare label the judge almost always catches, its lower end sits too high. We measured it above the true recall up to 47% of the time at 100 items (60% at 200), where it should be 2.5%, and that is the number `--gate-basis lower` reads. Wilson gets the boundary right but assumes independent draws, so when items carry several human labels (wide format, or long format with a rater), its sample size is the number of items behind the label, not the number of labels: a panel of three labelers who agree is closer to one draw than to three (counting labels, we measured 19.8% misses on such panels at 100 items; counting items, at most 2.0% for recall and 3.25% for precision). The bootstrap keeps an item's labels together too. Taking the lower of the two lower ends keeps both properties. Measured worst cases with both: at most 2.7% on the rare-label setups where the bootstrap alone failed, and, across all our setups at 500 items and up, 4.5% for recall and 3.75% for precision. An interval the bootstrap leaves undefined (see above) stays undefined.
- `dataset.judge_blank` lists `[id, labeler]` for each human label whose row has no judge label; the regression gate reads it.
- Each group also appears at the top level under its own name, as in 0.2.0, unless the name is one of the report's own keys (`all`, `gate`, `tool`, ...): then it is only under `groups`, with a warning. The gate always reads `all`.
- Adding a field, a check kind or a warning keeps `schema_version`. Removing or renaming a field, or changing its type, meaning or default, bumps it.
- `checks[].detail` and `gate.failures` are for people and may change; scripts should read `kind`, `passed` and the exit code.

## labels-needed

`judgeproof labels-needed` reads `[labels]` (the same table as `agreement`, so a pilot CSV is read the same way: columns, wide or long format, case, aliases, missing values) and `[labels_needed]`. Flag > file > default; every key has a flag of the same name (`judge_minority` is `--judge-minority`). `--human-col` (repeatable), `--id-col`, `--judge-col` and `--ignore-case` / `--no-ignore-case` set the `[labels]` keys. With several labelers, each (item, human label) is one pair, as in `agreement`.

```toml
[labels_needed]
pilot = "evals/pilot.csv"
width = 0.15
```

| Setting | Type | Default | Flag | Why this default |
|---|---|---|---|---|
| `pilot` | path | unset | `--pilot` | You either have pilot labels or you don't; without them, give `kappa` and `minority`. |
| `kappa` | number, −1 to 1 | unset | `--kappa` | Only you can guess it before labeling. |
| `minority` | share, between 0 and 1 | unset | `--minority` | As above: the share of the rarer label among human labels. |
| `judge_minority` | share, between 0 and 1 | same as `minority` | `--judge-minority` | Most judges use the rare label about as often as the humans; set it when yours doesn't. |
| `width` | number, between 0 and 2 | `0.2` | `--width` | A width of 0.2 is ±0.1 around kappa: enough to tell 0.5 from 0.7 (the gap between "moderate" and "substantial" on the usual reading scales). |
| `n` | list of whole numbers, 2 or more | `[25, 50, 100, 200, 400, 800, 1600]` | `--n` (repeat it) | Doubling steps cover pilots to large label sets, and the fit `width ≈ c / √n` uses the rows from 100 up. |
| `sims` | whole number, 1 or more | `200` | `--sims` | Measured over 10 seeds: the "about N labels" answer moved by 2–3% at 200 (167–170 on a balanced set, 698–716 with a 15% rare label), against 3–4% at 50–100 and 1% at 400, which takes four times as long (about 1 s per run at 200). |
| `reps` | whole number, 1 or more | `1000` | `--reps` | Too few resamples make every simulated CI too narrow and the answer too small: at 250 the balanced answer was 161–165, at 500 164–168, at 1,000 167–170 and at 2,000 168–170. 1,000 is within about 1% of 2,000 at half the time. |
| `seed` | whole number, 0 or more | `0` | `--seed` | The same input gives the same answer with the same numpy version. |

`labels-needed` is a simulation, so the third significant digit of its numbers (the widths, `c`, the label count) can differ between numpy versions, because numpy doesn't promise the same random stream across versions. The recommendation doesn't change: in our checks a numpy upgrade moved the answer by no more than a different `seed` does (the spread the `sims` row measures), for example about 170 or about 169 labels for the balanced case.

## position-bias

`judgeproof position-bias` reads `[position_bias]`. Flag > file > default; every key has a flag of the same name (`max_flip_rate` is `--max-flip-rate`).

```toml
[position_bias]
max_flip_rate = 0.1
```

| Setting | Type | Default | Flag | Why this default |
|---|---|---|---|---|
| `id_col` | string | `"id"` | `--id-col` | The 0.2.0 default. |
| `ab_col` | string | `"verdict_ab"` | `--ab-col` | The 0.2.0 default: the verdict with answer A shown first. |
| `ba_col` | string | `"verdict_ba"` | `--ba-col` | The 0.2.0 default: the verdict with answer B shown first. |
| `a_label` | string | `"A"` | `--a-label` | The 0.2.0 default; MT-Bench and most pairwise judges name the answers A and B. |
| `b_label` | string | `"B"` | `--b-label` | As above. |
| `reps` | whole number, 1 or more | `2000` | `--reps` | The same as `agreement`'s, for the same reason: 2,000 leaves 50 resamples in each tail of the 95% CI. Fewer warns (`only 25 resamples in each tail…`, the count rounded down). **From 0.4.0, fewer than 400 (under 10 per tail) will be an error**, as it already is for `agreement`; until then such a run works and its warning says so. |
| `seed` | whole number, 0 or more | `0` | `--seed` | The same input gives the same CI. |
| `max_flip_rate` | share, 0 to 1 | unset | `--max-flip-rate` | No gate has a default threshold. GPT-4 changed its verdict on 15.8% of MT-Bench items when the answers swapped; what your judge may get away with depends on what a wrong verdict costs you. The gate reads the point estimate, as in 0.2.0. |

Errors are exit 2, as for `agreement`: an unknown setting or table (the message names the closest one), a wrong type or range, a negative seed. A typo in another command's table doesn't fail this one.
