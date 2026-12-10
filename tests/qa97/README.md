# #97 attack rows: run data the reader didn't read must never pass

QA's rows for woqsi/ops#97. They were built **from the coordinator's decision only**: the last comment on #97, quoted at the top of `rows.py`. QA didn't read `fix/97`.

The problem: `input check` checks only what the run reader found. So a call the reader skipped is never required, and a judge that never saw it passes. On the base commit, 109 of these rows are false passes.

## Run

```bash
python -m pytest tests/test_attack_097.py             # the rows as tests
python -m tests.qa97 table --only-misses             # one table: row, basis, expected, got, status
python -m tests.qa97 snapshot                        # re-record today's verdicts (base commit only, see below)
```

## Groups

| Group | What | Expected |
|---|---|---|
| R1 | Another format's entries inserted into a Chat Completions or Anthropic run: Responses `function_call` / `custom_tool_call` / `mcp_call` / role-less `message`; Gemini `functionCall` / `functionResponse` (camel and snake case); LangChain `ai` / `tool`, `{type, data}`, `lc` constructor; role `ipython`; Vercel `tool-call` blocks; Bedrock `toolUse` / `toolResult`; a non-message `{"event": ...}` entry; chat entries inside an Anthropic run. Placed first, middle and last for three of them; 5 and 7 entries for the "at most 5, then and N more" rule | exit 2, naming where |
| R2 | Whole files in a format 0.2 doesn't read (Gemini lists, LangChain dumps, Agents SDK `to_input_list()`, Bedrock Converse, Vercel AI SDK), and runs with no events (rule (a)) | exit 2; a single-format file "looks like ..." |
| R3 | Data inside entries the reader does read: Anthropic `mcp_tool_use` / `mcp_tool_result`; Anthropic hosted tools (`server_tool_use` with `web_search`, `web_fetch`, `code_execution` or another `*_tool_result`); legacy OpenAI `function_call` | `mcp_*` → exit 2. Hosted → today's verdict plus "N hosted-tool call(s) (name …) were not checked" and a JSON `warnings` entry. Legacy → read and checked: exit 0 when the judge saw it, exit 1 (a failing tool-name item) when it didn't |
| R4 | The silent list and look-alikes: `system`, `developer`, `tool_calls: null` / `[]`, `function_call: null`, blank assistant messages, image, audio, thinking, document and search-result blocks, extra top-level keys, `is_error`. Also tool-shaped JSON *inside* a tool result, an argument value or message text, which must never be scanned | today's verdict exactly |
| R5 | Behaviour diff: every corpus case (default, `--preset strict`, the route's `--require`), every five-tools capture against the example run, and `agreement` on the four MT-Bench CSVs | today's verdict exactly |
| R6 | R1–R4 again with `--run-format` forced: exit-2 rows with both formats, and the others with their own format | exit 2 / today's verdict |
| R7 | Round 1 white-box rows on `fix/97` @ `2efe826`: Chat tool data that names no call (B1), block and depth limits, `mcp_*` and hosted blocks in other runs, legacy calls, naming at scale, forcing. `proposed` rows wait on the coordinator (xfail) | exit 2 / today's verdict / exit 1 |
| R8 | Round 2 on `fix/97` @ `85430c1`: the B1 class left open (`tool_calls` as one object; Anthropic `tool_use` with no name or with arguments outside `input`), a Chat file that must not "look like" Chat, and 12 real SDK exports (`sdk_exports.json`: openai, LangChain, Mistral, Ollama) that must read as on the base | exit 2 / today's verdict |
| R9 | Rounds 3–4 residuals, all `proposed` for 0.4.0: a result under a key other than `output` / `result` / `text`, call keys `function` / `calls`, flat arguments beside a `function` object | exit 2 (xfail until decided) |

**Basis.** Each row is either `stated` in the decision or `derived` from it by QA (12 rows). A miss on a derived row is an interpretation to settle with the coordinator, not automatically an Eng bug. The derived rows are:
- blank user and blank assistant messages count as no events;
- a `tool_calls` entry the reader can't read (a string, or a Chat `custom` tool call) must not pass;
- a Responses `message` item that *has* a role reads as today.

## What "today's verdict" means

`today.json` holds the verdicts of the line's base commit. A verdict is:
- the exit code;
- `passed` and `summary`;
- each item's `(part, step, tool, key, required, level, reason, coverage, passed)`.

Wording (`detail`) and paths are left out, because the rule is zero *verdict* changes. `agreement` reports are compared whole, apart from `judgeproof_version`.

The snapshot belongs to its line. This one was recorded on `release/0.2` @ `9406c41` (judgeproof 0.2.0, Python 3.12, numpy 2.5). Before the QA round on `release/0.3`, `rc/0.3.1` or `sprint4/eng`, re-record it **on that line's base commit, before the fix is merged**. Otherwise R4 and R5 compare against another version's verdicts.

## The error text

`test_error_message` is kept apart from `test_row`, so a wording miss can't hide behind a false pass, or be mistaken for one. It checks the rules from the decision (Product's messages, adopted):
- `error:` on stderr, and the run file named;
- the entry index (`[3]`), the marker (`function_call`, `functionCall`, `mcp_tool_use`, …) and the format it belongs to;
- what this version reads ("Chat Completions", "Anthropic Messages");
- no promised version;
- at most 5 entries named, then "and N more";
- "looks like …" (never "mixed") for a file that is entirely one other format;
- "no user message …" for rule (a).

Any report that does get written must also validate against the shipped `report.schema.json`. That matters because the hosted-tool rows need a top-level `warnings` field, and the 0.2 schema doesn't allow one yet.
