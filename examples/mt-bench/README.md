# MT-Bench: does GPT-4 agree with expert raters?

A reproduction of the judge-agreement study in Zheng et al. 2023, plus what kappa, per-label recall and CI width add to it. The full results are in [`RESULTS.md`](RESULTS.md).

Try the package on the data:

```bash
judgeproof agreement example.csv --group category          # A/B labels: kappa 0.75
judgeproof agreement example_stronger_weaker.csv           # same items, "did the weaker model win?": kappa 0.35, recall on upsets 29%
judgeproof labels-needed --pilot example_stronger_weaker.csv
```

To rebuild every number and chart from the raw data (hash-checked, about 15 seconds after a 1.4 MB download):

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -I analysis.py
```

Data: `lmsys/mt_bench_human_judgments` (CC-BY-4.0) and FastChat's MT-Bench questions (Apache-2.0). Cite Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena".
