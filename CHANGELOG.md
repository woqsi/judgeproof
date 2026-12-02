# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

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

[0.1.2]: https://github.com/woqsi/judgeproof/releases/tag/v0.1.2
[0.1.1]: https://github.com/woqsi/judgeproof/releases/tag/v0.1.1
[0.1.0]: https://github.com/woqsi/judgeproof/releases/tag/v0.1.0
