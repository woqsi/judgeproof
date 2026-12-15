# Notice: third-party text in this folder

The `.prompt.txt` and `.request.json` files in the folders below contain other projects' judge prompt templates. They are **not covered by judgeproof's MIT License**. Each keeps its project's licence:

| Folders | Project | Licence |
|---|---|---|
| `deepeval-testcase`, `deepeval-trace` | DeepEval 4.3.4, Copyright [2024] [Confident AI Inc.] | Apache License 2.0 |
| `inspect-default`, `inspect-history` | inspect_ai 0.3.289, Copyright (c) 2024 UK AI Security Institute | MIT License |
| `opik-task-completion`, `opik-trajectory` | Opik 2.2.143, Copyright (c) Comet ML, Inc | Apache License 2.0 |
| `phoenix-tool-selection`, `phoenix-tool-invocation`, `phoenix-tool-response` | arize-phoenix-evals 3.10.0, Copyright 2024 and 2025 Arize AI, Inc. All Rights Reserved. | **Elastic License 2.0, not MIT** |
| `promptfoo-llm-rubric`, `promptfoo-goal-success` | promptfoo 0.125.1, Copyright (c) Promptfoo 2025 | MIT License |

**These files are modified:** each is the tool's template with its placeholders filled in with our own test conversation, recorded as the request the tool sent. The `.meta.json` files are our own.

Sources, upstream files and the full licence texts and notices: `THIRD_PARTY_NOTICES.md` and the `LICENSES` folder at the top of the judgeproof repository and source distribution.
