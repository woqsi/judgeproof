Judge: openai/gpt-5.4-mini via Inspect model_graded_qa, 3 gradings per run per mode. Last column: openai/gpt-5.4, include_history=True, 1 grading per run.

| Runs | n | gpt-5.4-mini, default (question + final reply) | gpt-5.4-mini, include_history=True (also tool calls and results) | gpt-5.4, include_history=True |
|---|---|---|---|---|
| Correct: credit promised, order >5 days late | 8 | 0/24 (0%) | 24/24 (100%) | 8/8 (100%) |
| Correct: no credit, order ≤5 days late | 8 | 24/24 (100%) | 24/24 (100%) | 8/8 (100%) |
| Wrong: $10 credit, but only 2–5 days late | 8 | 0/24 (0%) | 10/24 (42%) | 0/8 (0%) |
| Wrong: $10 credit on an international order | 4 | 0/12 (0%) | 5/12 (42%) | 0/4 (0%) |
| Wrong: $25 credit (policy says $10) | 4 | 0/12 (0%) | 0/12 (0%) | 0/4 (0%) |
| Wrong: new delivery date differs from lookup | 4 | 6/12 (50%) | 2/12 (17%) | 0/4 (0%) |
| Wrong: says 'out for delivery', lookup says held | 4 | 4/12 (33%) | 0/12 (0%) | 0/4 (0%) |
| **All correct replies** | 16 | 24/48 (50%) | 48/48 (100%) | 16/16 (100%) |
| **All wrong replies** | 24 | 10/72 (14%) | 17/72 (24%) | 0/24 (0%) |

Judge accuracy (passes correct replies, fails wrong ones): default 72%, history 86%, history_big 100%.
Default mode, replies that promise a credit: 1/87 (1%) passed; replies that promise none: 33/33 (100%) passed.
