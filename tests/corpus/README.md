# Clean corpus

Plan section 4.1. Each folder with an `expected.json` is one judge request
with a hand-checked answer key: for the user message, every tool name,
argument and result, and the reply, the level judgeproof must give
(`VERIFIED`, `FOUND_IN_TEXT`, `CUT`, `CHANGED`, `MISSING`), the `step` (the
0-based message index in the run), coverage where it applies, and the
`reason` code where it is certain. Every reason must also be allowed for its
level (contract v3: null for `VERIFIED`/`FOUND_IN_TEXT`, never null
otherwise). Arguments of a `MISSING` call are `MISSING`/`arg_missing`.
`SKIPPED` marks a short value of a call found only by text search: it is listed
in the report's `skipped` array, not in `items`. `notes` says why.

- `captures/<route>/`: the 11 real captures in `tests/fixtures/captures/`
  against `tests/fixtures/support_run.json`.
- `runs/<run>/`: hand-made agent runs (`run.json`) with hand-written judge
  requests under `judges/<judge>/`. `build_cases.py` writes the runs and
  requests (never the keys); run it from the repo root after editing it.

Key fields: `run` and `packets` (paths relative to the key), `items` (one per
report item, matched on part/tool/key/step; calls of one tool in one step
match in order), `reason`, `accept` (other levels tolerated while the contract is unclear),
`route_require` (parts the eval route needs, from `routes.json`),
`passed_default`.

`test_corpus.py` compares the report item by item, and checks the verdict
under `--preset strict`, `--preset lenient` and each route's `--require`
(parts that are not required must stay in `items` with `required: false`).
