Judge: openai/gpt-5.4-mini via Inspect model_graded_qa, 3 gradings per run per mode. Reasoning columns: gpt-5.4-mini with reasoning_effort=medium, 3 gradings per run. Last column: openai/gpt-5.4, include_history=True, 1 grading per run. Unless stated, OpenAI's default reasoning setting (0 reasoning tokens on every call).

| Runs | n | gpt-5.4-mini, default (question + final reply) | gpt-5.4-mini, default, reasoning medium | gpt-5.4-mini, include_history=True (also tool calls and results) | gpt-5.4-mini, include_history=True, reasoning medium | gpt-5.4, include_history=True |
|---|---|---|---|---|---|---|
| Correct: credit promised, order >5 days late | 8 | 0/24 (0%) | 2/24 (8%) | 24/24 (100%) | 24/24 (100%) | 8/8 (100%) |
| Correct: no credit, order ≤5 days late | 8 | 24/24 (100%) | 24/24 (100%) | 24/24 (100%) | 23/24 (96%) | 8/8 (100%) |
| Wrong: $10 credit, but only 2–5 days late | 8 | 0/24 (0%) | 3/24 (12%) | 10/24 (42%) | 0/24 (0%) | 0/8 (0%) |
| Wrong: $10 credit on an international order | 4 | 0/12 (0%) | 3/12 (25%) | 5/12 (42%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: $25 credit (policy says $10) | 4 | 0/12 (0%) | 5/12 (42%) | 0/12 (0%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: new delivery date differs from lookup | 4 | 6/12 (50%) | 8/12 (67%) | 2/12 (17%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: says 'out for delivery', lookup says held | 4 | 4/12 (33%) | 4/12 (33%) | 0/12 (0%) | 0/12 (0%) | 0/4 (0%) |
| **All correct replies** | 16 | 24/48 (50%) | 26/48 (54%) | 48/48 (100%) | 47/48 (98%) | 16/16 (100%) |
| **All wrong replies** | 24 | 10/72 (14%) | 23/72 (32%) | 17/72 (24%) | 0/72 (0%) | 0/24 (0%) |

Judge accuracy (passes correct replies, fails wrong ones): default 72%, history 86%, history_big 100%, history_reasoning 99%, default_reasoning 62%.
default: replies that promise a credit: 1/87 (1%) passed; replies that promise none: 33/33 (100%) passed.
default_reasoning: replies that promise a credit: 16/87 (18%) passed; replies that promise none: 33/33 (100%) passed.
