# Settings for `input check`

`judgeproof input check` works without any settings. This page lists the settings you can change, the default of each one, and why the default is what it is.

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

Input-check settings sit under an `[input]` table. In `pyproject.toml` that table is `[tool.judgeproof.input]`.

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
