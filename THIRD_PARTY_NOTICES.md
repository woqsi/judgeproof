# Third-party notices

judgeproof is licensed under the MIT License in [LICENSE](LICENSE), Copyright (c) 2026 Woq. That licence covers judgeproof's own code and text only.

**The MIT License does not cover the third-party parts of the files listed below.** They contain text or data made by other projects and keep those projects' licences. The full licence texts and notices are in the [LICENSES](LICENSES) folder. Each folder of captured prompts also has a short `NOTICE.md` at its top.

Where these files are:

- **In this repository and in the source distribution (sdist) on PyPI:** the files under `tests/` named below.
- **In this repository only:** the files under `examples/` named below.
- **In the wheel:** none of them. The installed package contains only judgeproof's own code.

## 1. Captured judge prompts (DeepEval, Inspect, Opik, Phoenix, promptfoo)

judgeproof checks what an evaluation tool actually sends to its judge model. To test that, we ran each tool against a local stand-in for the judge and recorded each request. The `.prompt.txt` and `.request.json` files in each capture folder below contain that tool's built-in judge prompt template, with its placeholders filled in with our own test conversation, so **each file is a modified copy** of part of the tool's template. The `.meta.json` files beside them are our own (time, model name, size).

The capture folders are `tests/fixtures/captures/<name>/` and, identical copies, `examples/five-tools/captures/<name>/`.

### DeepEval

- **Folders:** `deepeval-testcase` (files 0001 and 0002), `deepeval-trace` (files 0003 and 0004).
- **Source:** DeepEval 4.3.4 (tag `python-v4.3.4`), the TaskCompletionMetric templates in `deepeval/metrics/task_completion/templates/`, https://github.com/confident-ai/deepeval
  - files 0001: `extract_goal_and_outcome.txt`;
  - files 0003: `extract_task_and_outcome_from_trace.txt`;
  - files 0002 and 0004: `generate_verdict.txt`.
- **Licence:** Apache License 2.0. Copyright line from DeepEval's licence: "Copyright [2024] [Confident AI Inc.]". Full text: `LICENSES/Apache-2.0-deepeval.txt`. DeepEval has no NOTICE file.
- **Changed:** yes. The templates' placeholders are filled in with our test data. Nothing else was changed.

### Inspect

- **Folders:** `inspect-default` (file 0005), `inspect-history` (file 0006).
- **Also:** `examples/real-judge/logs/` (in this repository only): 11 Inspect log files (`.eval`, five at the top and six in `pilot/`). They are zip archives; most of the JSON files inside them contain the same `model_graded_qa()` template filled in with our test data. They also hold the judge model's replies.
- **Source:** inspect_ai 0.3.289 (tag `0.3.289`), the `model_graded_qa()` template in `src/inspect_ai/scorer/_model.py`, https://github.com/UKGovernmentBEIS/inspect_ai
- **Licence:** MIT License. Copyright (c) 2024 UK AI Security Institute. Full text: `LICENSES/MIT-inspect_ai.txt`.
- **Changed:** yes. The template's placeholders are filled in with our test data.

### Opik

- **Folders:** `opik-task-completion` (files 0007 and 0008), `opik-trajectory` (file 0009).
- **Source:** Opik 2.2.143 (tag `2.2.143`), https://github.com/comet-ml/opik
  - files 0007 and 0008: the G-Eval template, `sdks/python/src/opik/evaluation/metrics/llm_judges/g_eval/template.py`;
  - file 0009: the trajectory accuracy template, `sdks/python/src/opik/evaluation/metrics/llm_judges/trajectory_accuracy/templates.py`.
- **Licence:** Apache License 2.0. Copyright (c) Comet ML, Inc. Full text: `LICENSES/Apache-2.0-opik.txt`. Opik has no NOTICE file.
- **Changed:** yes. The templates' placeholders are filled in with our test data.

### Phoenix (arize-phoenix-evals): Elastic License 2.0, not MIT

- **Folders:** `phoenix-tool-selection` (file 0010), `phoenix-tool-invocation` (file 0011), `phoenix-tool-response` (file 0012).
- **Source:** arize-phoenix-evals 3.10.0 (tag `arize-phoenix-evals-v3.10.0`), the tool selection, tool invocation and tool response handling classification evaluator templates in `prompts/classification_evaluator_configs/` of the Phoenix repository, https://github.com/Arize-ai/phoenix
- **Licence:** **Elastic License 2.0 (ELv2).** These files are **not** under the MIT License, and nothing in judgeproof's licence changes their terms. If you copy or redistribute them, the ELv2 terms apply to them. Full text: `LICENSES/Elastic-2.0-phoenix-evals.txt`.
- **Arize's notices, unchanged:**
  - the arize-phoenix-evals package: "Copyright 2024 Arize AI, Inc. All Rights Reserved.", in full in `LICENSES/IP_NOTICE-phoenix-evals.txt`;
  - the Phoenix repository, where the templates live: "Copyright 2025 Arize AI, Inc. All Rights Reserved.", in full in `LICENSES/IP_NOTICE-phoenix.txt`.

  Both notices also say that portions of Arize's code are covered by U.S. patents.
- **Modified:** yes. As ELv2 requires, we state that we modified the software: these files are the Phoenix templates with their placeholders filled in with our test data, recorded as the request Phoenix sent. They contain only prompt text, no Phoenix program code.

### promptfoo

- **Folders:** `promptfoo-llm-rubric` (file 0013), `promptfoo-goal-success` (file 0014).
- **Source:** promptfoo 0.125.1 (tag `0.125.1`), the `llm-rubric` and goal success grading prompts in `src/prompts/grading.ts`, https://github.com/promptfoo/promptfoo
- **Licence:** MIT License. Copyright (c) Promptfoo 2025. Full text: `LICENSES/MIT-promptfoo.txt`.
- **Changed:** yes. The templates' placeholders are filled in with our test data.

## 2. Single sentences in the test corpus

Some test judges in the corpus imitate the layout of other tools' prompts. Three of them start with one sentence taken from a tool's template; the rest of each prompt is our own text.

- **DeepEval** (Apache-2.0, see above): the sentence starting "Given an agentic workflow comprised of a human input, AI response, and tools used by the AI", shortened. Files: `tests/corpus/build_cases.py` and `tests/corpus/runs/nested-ticket/judges/json-in-text/packet.json`.
- **Inspect** (MIT, see above): "You are assessing a submitted answer on a given task based on a criterion." Files: `tests/corpus/build_cases.py` and `tests/corpus/runs/nested-ticket/judges/call-syntax/packet.json`.
- **Opik** (Apache-2.0, see above): "You are an expert evaluator of ReAct-style agent trajectories". Files: `tests/corpus/build_cases.py`, `tests/corpus/runs/long-retrieval/judges/react-full/packet.json`, `tests/corpus/runs/long-retrieval/judges/react-truncated/packet.json` and `tests/corpus/runs/anthropic-multilingual/judges/react-text/packet.json`.

The packets in `tests/corpus/runs/support/judges/` (`gemini-envelope`, `responses-envelope`, `responses-items`, `native-anthropic`) set out our own test data under field labels in the style of DeepEval and Inspect ("Tools Called:", "Input Parameters:", "Output:"). They contain no other text from those projects.

## 3. MT-Bench human judgments (data)

- **Files:** `tests/fixtures/mtbench_binary.csv`, `tests/fixtures/mtbench_stronger_weaker.csv`, and identical copies in `examples/mt-bench/example.csv` and `examples/mt-bench/example_stronger_weaker.csv`.
- **Source:** the `lmsys/mt_bench_human_judgments` dataset on Hugging Face, revision `f7d2896d2cc5d80f8b55c2bbc722613555233c25`, https://huggingface.co/datasets/lmsys/mt_bench_human_judgments, by LMSYS, from Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena". The category names come from the MT-Bench questions in FastChat (https://github.com/lm-sys/FastChat).
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. Full text: `LICENSES/CC-BY-4.0.txt`. The data is provided as is, without warranties, as that licence says.
- **Changed:** yes. `examples/mt-bench/analysis.py` builds these files from the dataset. For each item (one question, one pair of models, one turn) it takes the expert majority vote and GPT-4's verdict, keeps only items where both picked one model (no "tie" and a clear majority), and writes an id, the two labels, the category and the turn. In `*_stronger_weaker.csv` the labels are renamed from "model A won / model B won" to "stronger / weaker model won".

## Questions

If you think something here is missing or wrong, please open an issue at https://github.com/woqsi/judgeproof/issues.
