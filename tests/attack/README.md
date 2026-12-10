# Attack suite

Plan section 4.2. The suite takes every answer-keyed judge request in
`tests/corpus/`, applies each change from the plan's table, and checks
`judgeproof input check` against the right answer for that change. It reads
only the JSON report (`--json`) and the exit code.

## Run it

```bash
python -m pytest tests/attack            # tests, then the full table at the end
python -m tests.attack --only-misses     # just the table, only rows that are not OK
python -m tests.attack --out table.txt   # full table to a file; exit 1 on any gate miss
```

Set `JUDGEPROOF_ATTACK_TABLE=path` to have pytest also write the table to a
file (for a CI artifact).

## The tests

- `test_no_false_pass_or_false_fail[request]` is the release gate: no
  must-fail row may pass, no must-pass row may fail, and judgeproof must not
  crash or skip the report.
- `test_right_level_and_reason[request]` is stricter: the item the change hit
  must have the level, coverage and `reason` code the contract gives (for
  example `CHANGED` with reason `value_changed`), every reason must be allowed
  for its level, and `summary` must agree with `items` and `skipped`. The
  suite never reads `detail` text.
- `test_call_shown_only_as_an_example_does_not_count[request]` runs the
  `example_fewshot` / `example_rubric` rows: the real call is removed and the
  exact call is shown only as an example in the rubric or system prompt. They
  are outside the gate on purpose; if judgeproof can't catch them, contract v3
  decision 2 puts that in the README's "What it can't do".
- `test_generator.py` checks the generator itself, with no judgeproof
  involved: every change really lands in the request.

## Reading the table

One row per change to one request:

| column | meaning |
|---|---|
| change | what was done, e.g. `remove_call`, `prose`, `cut_result`, `reformat_yaml` |
| request | the corpus case (`captures/<route>` or `runs/<run>/judges/<judge>`) |
| target | which call, argument, field or result was changed |
| expected | `fail` or `pass`, then the level each targeted item must get (`a/b` = either) |
| got | judgeproof's top-level verdict, then the levels it gave those items |
| verdict | `OK`, `FALSE PASS`, `FALSE FAIL`, `WRONG LEVEL` (right verdict, wrong level, coverage or reason), or `ERROR` (crash or no report) |

Every row runs with `--require` set to the parts that pass on the clean
request, so the clean request passes and a must-fail row that passes is a
real false pass.

`identity` rows are the clean request rewritten by the test helpers with no
change; they must pass with the full answer key. `reorder_within_step` swaps
two calls of one step and must also pass (order inside a step is ignored).

Contract v3 rows worth knowing: `drop_arg` (an argument left out of a parsed
call must be `MISSING`/`arg_missing`, short values included), `redact_*_allowed`
(an allowed marker passes but stays `CHANGED`/`redacted`; a whole result or
arguments object replaced by it fails), `cut_string_field` and
`cut_json_result` (`CUT`/`truncated`).

In expected levels, `SKIPPED` means the value must not be an item but an entry
in the report's top-level `skipped` array (6h rule 3).
