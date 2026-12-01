# Judge vs human labels: GPT-4 vs expert votes on MT-Bench

Experiment behind Woq's blog post "How to check your LLM judge against human labels". Run on 2026-11-12. Every number here comes from `results.json`, written by `analysis.py` (seed 2026, 2,000 bootstrap resamples per CI). A rerun from a fresh venv and a fresh download gave a byte-identical `results.json`.

All CIs are 95% percentile bootstrap intervals that resample **items** (an item's votes stay together). "Kappa" is Cohen's kappa.

## The numbers that matter most

| # | Finding | Number |
|---|---|---|
| 1 | GPT-4 vs expert majority, items where both picked a winner (n = 984) | agreement **87.4%** (85.4–89.4%), kappa **0.75** (0.71–0.79) |
| 1b | Same, ties kept as a third label (n = 1,451) | agreement **70.6%** (68.4–72.9%), kappa **0.55** (0.51–0.58) |
| 2 | Human ceiling, same 734 items: one expert vs another, vs GPT-4 vs one expert (binary) | experts **81.4%**, kappa **0.63** (0.56–0.69); GPT-4 **84.0%**, kappa **0.68** (0.63–0.73). Paired difference in kappa **+0.05 (−0.01 to +0.11)**: GPT-4 can't be told apart from a second expert |
| 3 | Reproduction of the paper's agreement tables | **12 of 12** published cells reproduced exactly (vote counts and rounded %) |
| 4 | Accuracy trap: relabel each pair as "did the stronger model win?" | the stronger model wins **85.0%** of the time, so a judge that always says so scores **85.0% agreement, kappa 0**. GPT-4: **87.4%, kappa 0.35** (0.26–0.43). When experts saw an upset, GPT-4 agreed on **43 of 148 (29%)** |
| 4b | Upsets, like-for-like on the same items | when one expert votes for the weaker model, a second expert agrees **55%** (47–64%) of the time and GPT-4 **30%** (21–39%). Gap **−25 pts (−34 to −16)** |
| 5 | Labels needed for a usable kappa CI | balanced labels (κ ≈ 0.75): CI width **0.26 at 100 labels, 0.19 at 200, 0.13 at 400**. Rare label (15%, κ ≈ 0.35): **0.52 at 100, 0.38 at 200, 0.27 at 400**. For ±0.1 you need about **170** labels (balanced) vs about **710** (rare label) |
| 6 | Position bias: GPT-4's verdict changed when the two answers were swapped | **380 of 2,400 (15.8%)** |

Read 2 and 4b together. Overall, GPT-4 agrees with experts about as well as experts agree with each other, which is the paper's headline and reproduces here. But it sides with the stronger model more often than experts do (93.7% of binary items vs 85.0%), so it misses about half the upsets a second expert would catch. Raw agreement hides this. Kappa on the imbalanced label and per-label recall show it.

## Data

| Source | Version | SHA-256 |
|---|---|---|
| `lmsys/mt_bench_human_judgments` (Hugging Face, CC-BY-4.0), splits `human` and `gpt4_pair` | revision `f7d2896d2cc5d80f8b55c2bbc722613555233c25` | human `4877bc46…f5769`, gpt4_pair `57068327…e71` |
| FastChat `fastchat/llm_judge/data/mt_bench/question.jsonl` (Apache-2.0) | commit `b494d0c6b4e7935f1764f8439e75da3e66beccc7` | `119565ad…44f7` |

Full hashes are in `analysis.py`. The script refuses a file whose hash differs. **Attribution:** CC-BY-4.0 requires anyone republishing the numbers to credit the data: Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (LMSYS).

What is in it:
- **Human split: 3,355 votes**, not the ~3,360 often quoted. 2,668 come from 58 expert labelers (`expert_*`), 687 from 7 of the paper's authors (`author_*`).
- **GPT-4 split: 2,400 verdicts** = 80 questions × 15 model pairs × 2 turns, one verdict per item. The models are GPT-4, GPT-3.5-turbo, Claude-v1, Vicuna-13B, Alpaca-13B and LLaMA-13B. Each verdict is already the result of two GPT-4 calls, one per answer order. When the two calls disagreed, the label is `tie (inconsistent)` (380 verdicts).
- 8 categories of 10 questions each: writing, roleplay, reasoning, math, coding, extraction, stem, humanities.

## How items were matched (analysis 1)

- **Item** = question + unordered model pair + turn.
- **Pair order:** every vote is rewritten with the two models in alphabetical order (A = the name that sorts first), and the winner is flipped when the pair was shown the other way round. This flipped 1,411 expert votes and 1,440 GPT-4 verdicts. It is the same key FastChat's own agreement script uses.
- **Humans = the 58 experts only**, as in the paper (FastChat's `compute_agreement.py` treats authors as a separate judge type). Including authors is a sensitivity check below.
- **Matching:** 1,633 items have at least one expert vote, and **all 1,633 have a GPT-4 verdict** (no unmatched votes). The other 767 GPT-4 items have no expert vote and are unused. With authors included, 1,814 items match.
- **Votes per item:** 1 vote: 899 items; 2: 507; 3: 167; 4: 50; 5: 6; 6: 4. So **734 items have 2+ expert votes.**
- **Several votes on one item.** Main analysis: the **majority vote**, meaning the label with strictly the most votes. **182 items have no majority** (e.g. one A and one B) and are left out of the majority analyses. That leaves 1,451 items: 624 A, 537 B, 290 tie. The check is **per-vote**: GPT-4's verdict is compared with every expert vote (2,668 comparisons), which is the paper's own method.
- **Ties:** GPT-4's `tie (inconsistent)` counts as a tie, as in the paper. "3 classes" keeps A / tie / B. **"Binary"** keeps only items where both the expert majority and GPT-4 picked a winner: **984 items**.
- **Duplicates:** no expert voted twice on an item. One author (`author_0`) voted twice on question 128, turn 1, claude-v1 vs gpt-3.5-turbo (both "tie"). Only the authors-included check is affected, and it keeps the first vote.

## 2. GPT-4 vs experts

| Comparison | Labels | Comparisons | Items | Agreement (95% CI) | Kappa (95% CI) |
|---|---|---|---|---|---|
| GPT-4 vs expert majority | 3 classes (ties kept) | 1,451 | 1,451 | 70.6% (68.4% to 72.9%) | 0.55 (0.51 to 0.58) |
| GPT-4 vs each expert vote | 3 classes (ties kept) | 2,668 | 1,633 | 65.8% (63.7% to 67.8%) | 0.48 (0.44 to 0.51) |
| GPT-4 vs expert majority | binary (ties dropped) | 984 | 984 | 87.4% (85.4% to 89.4%) | 0.75 (0.71 to 0.79) |
| GPT-4 vs each expert vote | binary (ties dropped) | 1,723 | 1,111 | 84.6% (82.6% to 86.7%) | 0.69 (0.65 to 0.73) |

Majority-vote numbers run 3–5 points higher than per-vote ones because a majority label is less noisy than one person's vote. A startup usually has **one** labeller per example, so the per-vote rows are the closer analogue.

**Confusion matrix, binary, vs majority** (rows: experts, columns: GPT-4), chart `charts/confusion_binary.png`:

| | GPT-4: A better | GPT-4: B better |
|---|---|---|
| **Experts: A better** | 470 | 62 |
| **Experts: B better** | 62 | 390 |

Precision and recall: A 88.3% / 88.3%, B 86.3% / 86.3%. (The two off-diagonal cells happen to be equal, so precision equals recall.)

**Confusion matrix, 3 classes, vs majority:**

| | GPT-4: A | GPT-4: tie | GPT-4: B |
|---|---|---|---|
| **Experts: A** | 470 | 92 | 62 |
| **Experts: tie** | 66 | 165 | 59 |
| **Experts: B** | 62 | 85 | 390 |

## 3. Human vs human: the ceiling

These rows use only the 734 items with 2+ expert votes. Expert vs expert compares every pair of votes on an item. GPT-4 is compared with each of those same votes, so the comparison is like-for-like. Expert-pair kappa is computed on a symmetric table (each pair counted both ways), which is the two-rater Scott/Fleiss form. The difference column uses one shared set of bootstrap weights, so its CI is for the difference itself.

| Labels | Expert vs expert (pairs) | GPT-4 vs each expert vote (votes) | GPT-4 minus experts, paired |
|---|---|---|---|
| 3 classes: agreement | 64.8% (61.6% to 68.1%) (n=1,428) | 65.3% (62.5% to 68.0%) (n=1,769) | +0.6 pts (−2.9 to +3.9) |
| 3 classes: kappa | 0.46 (0.41 to 0.50) | 0.47 (0.42 to 0.51) | +0.01 (−0.04 to +0.06) |
| binary: agreement | 81.4% (78.2% to 84.7%) (n=953) | 84.0% (81.4% to 86.6%) (n=1,147) | +2.5 pts (−0.4 to +5.4) |
| binary: kappa | 0.63 (0.56 to 0.69) | 0.68 (0.63 to 0.73) | +0.05 (−0.01 to +0.11) |

**Reproducing the paper (sanity check).** Zheng et al. 2023 (arXiv 2306.05685v4), Table 5, and the "Human-M" column of appendix Table 14. S1 = ties kept (inconsistent GPT-4 counted as tie); S2 = any comparison involving a tie dropped. The method follows FastChat's `compute_agreement.py` (commit `b2f187c`): experts only, every vote, every pair, turns separately.

| Turn | Comparison | Setup | Ours | Paper | Match |
|---|---|---|---|---|---|
| 1 | GPT-4 vs expert | S1 | 66.0% (n=1,343) | 66% (n=1,343) | yes |
| 1 | GPT-4 vs expert | S2 | 84.6% (n=859) | 85% (n=859) | yes |
| 1 | expert vs expert | S1 | 63.0% (n=721) | 63% (n=721) | yes |
| 1 | expert vs expert | S2 | 81.0% (n=479) | 81% (n=479) | yes |
| 1 | GPT-4 vs expert majority | S1 | 67.0% (n=821) | 67% (n=821) | yes |
| 1 | GPT-4 vs expert majority | S2 | 84.7% (n=546) | 85% (n=546) | yes |
| 2 | GPT-4 vs expert | S1 | 65.7% (n=1,325) | 66% (n=1,325) | yes |
| 2 | GPT-4 vs expert | S2 | 84.6% (n=864) | 85% (n=864) | yes |
| 2 | expert vs expert | S1 | 66.6% (n=707) | 67% (n=707) | yes |
| 2 | expert vs expert | S2 | 81.9% (n=474) | 82% (n=474) | yes |
| 2 | GPT-4 vs expert majority | S1 | 67.7% (n=812) | 68% (n=812) | yes |
| 2 | GPT-4 vs expert majority | S2 | 85.3% (n=557) | 85% (n=557) | yes |

One mismatch came up along the way and is now resolved. FastChat's script has no code for the majority-vote ("Human-M") column. The paper says only that an evenly split item gets half credit. Our first S2 version (drop tie votes, then take the majority) got the percentages right but counts 4 too high (550 vs 546, 561 vs 557). The rule that reproduces both counts and percentages: **drop items whose expert majority is only "tie", then score GPT-4 against the majority of the remaining non-tie votes, with half credit for a split.** This rule is inferred from the numbers, not documented by the authors. Our own main analysis uses a stricter majority (items with no majority are dropped, not half-credited) and pools both turns, so its numbers differ slightly from this table by design.

The paper's headline, "GPT-4 agrees with humans as well as humans agree with each other", holds up. On binary items GPT-4 is 2.5 points higher than expert vs expert, but the paired CI includes zero.

## 4. The accuracy trap

**In the A/B labels used above**, A vs B is close to balanced (54% A among binary items). So a judge that always says the most common label scores only **54.1%** (binary) or **43.0%** (3 classes), both with kappa 0. The trap doesn't show here.

**Relabelled as "did the stronger model win?"** This turns the pairwise data into something shaped like a pass/fail eval with a rare "fail". Models are ranked by their win rate in the expert votes (a tie counts as half a win): GPT-4 74.1%, Claude-v1 65.3%, GPT-3.5-turbo 64.6%, Vicuna-13B 48.3%, Alpaca-13B 29.8%, LLaMA-13B 16.1%. Each item becomes S (stronger model won), tie, or W (weaker model won, an "upset"). Agreement is identical to the A/B version, because only the label names change. Kappa is not, because it corrects for how common each label is.

| Binary items (n = 984) | Agreement | Kappa |
|---|---|---|
| Always "stronger model won" | 85.0% | 0 |
| GPT-4 | 87.4% (85.3% to 89.4%) | 0.35 (0.26 to 0.43) |

With ties (n = 1,451; experts: 66.3% S, 20.0% tie, 13.7% W): always-S scores 66.3%, kappa 0. GPT-4 scores 70.6%, kappa 0.38 (0.34 to 0.43).

Binary confusion matrix (rows: experts, columns: GPT-4), chart `charts/confusion_binary_stronger_weaker.png`:

| | GPT-4: stronger better | GPT-4: weaker better |
|---|---|---|
| **Experts: stronger better** | 817 | 19 |
| **Experts: weaker better** | 105 | 43 |

Recall on upsets is **29.1%** (43/148); precision is 69.4% (43/62). GPT-4 calls the stronger model the winner on 93.7% of these items; experts do so on 85.0%.

**Is that worse than a second expert?** Same 734 multi-vote items, this framing:

| Binary | Expert vs expert | GPT-4 vs each expert vote | GPT-4 minus experts, paired |
|---|---|---|---|
| Agreement | 81.4% (78.2% to 84.5%) | 84.0% (81.3% to 86.6%) | +2.5 pts (−0.4 to +5.5) |
| Kappa | 0.44 (0.34 to 0.52) | 0.34 (0.24 to 0.43) | −0.10 (−0.20 to −0.003) |
| When an expert votes "weaker won", the other side agrees | 55.4% (46.6% to 63.5%) | 30.0% (21.0% to 38.6%) | −25.5 pts (−34.4 to −16.1) |

With ties kept: kappa 0.36 vs 0.32, difference −0.04 (−0.11 to +0.02). Upset agreement 44.9% vs 23.1%, difference −21.9 pts (−30.1 to −13.9).

**Is it self-preference?** Partly. Splitting binary items by whether GPT-4's own answer is in the pair:

| | Items | Expert upsets | GPT-4 agrees on upsets | Kappa |
|---|---|---|---|---|
| GPT-4's own answer in the pair | 352 | 54 | 9 (16.7%, CI 7.4% to 27.8%) | 0.18 (0.05 to 0.32) |
| GPT-4's answer not in the pair | 632 | 94 | 34 (36.2%, CI 26.6% to 45.7%) | 0.44 (0.33 to 0.55) |

Even without its own answer in the pair, GPT-4 picks the stronger model on 93.2% of items vs experts' 85.1%.

**Why kappa moves when the labels are renamed.** Kappa subtracts the agreement you'd expect by chance from each side's label rates. With A/B labels those rates are near 50/50, so chance agreement is about 0.50. With S/W labels both sides say S most of the time, so chance agreement is about 0.81 for GPT-4 vs experts. It's higher still for GPT-4 than for expert pairs, because GPT-4 says S even more often. So the same 87.4% agreement is kappa 0.75 in one framing and 0.35 in the other. An orientation-free kappa (each item counted once each way round) is 0.748 binary and 0.546 with ties, so the alphabetical A/B kappa (0.746 / 0.545) is effectively orientation-free. **In practice:** a startup's pass/fail labels are usually imbalanced like the S/W framing, so the S/W numbers are the honest analogue. Always report per-label recall alongside kappa.

## 5. How many labels you need

Method: take the 984 binary items. For each n, draw 400 random subsets of n items (without replacement). Bootstrap a 95% CI for kappa on each subset (2,000 resamples) and record its width. "All" is the full set (one CI). As a check, we also record how often a subset's CI contains the kappa of all 984 items. That should be about 95%.

| Labelled items | A/B labels: median CI width (IQR) | CIs containing pool kappa | Stronger/weaker labels: median CI width (IQR) | CIs containing pool kappa |
|---|---|---|---|---|
| 25 | 0.55 (0.41 to 0.60) | 94.8% | 0.84 (0.16 to 1.00) | 68.0% |
| 50 | 0.36 (0.33 to 0.42) | 96.2% | 0.70 (0.60 to 0.78) | 88.8% |
| 100 | 0.26 (0.24 to 0.28) | 95.2% | 0.52 (0.48 to 0.57) | 93.5% |
| 200 | 0.19 (0.17 to 0.19) | 97.2% | 0.38 (0.36 to 0.40) | 97.0% |
| 400 | 0.13 (0.13 to 0.14) | 99.5% | 0.27 (0.26 to 0.28) | 98.5% |
| 984 (all) | 0.08 | n/a | 0.17 | n/a |

The two label sets differ like this:
- **A/B labels:** 46% of human labels are in the smaller class; pool kappa 0.75.
- **Stronger/weaker labels:** 15% in the smaller class; pool kappa 0.35.

Chart: `charts/kappa_ci_width_vs_labels.png`.

CI width falls roughly as c/√n:
- **A/B labels:** c ≈ 2.62, so about **172 labels** for a width of 0.2 (±0.1) and **687** for 0.1 (±0.05).
- **Stronger/weaker labels:** c ≈ 5.32, so about **708** for 0.2 and **2,831** for 0.1 (extrapolated beyond the 984 we have).

Caveats for the advice:
- **Width depends on the label mix and on kappa itself.** These two cases bracket a typical startup set: balanced and good, vs rare-failure and weaker. A team's own numbers will differ, so they should run `judgeproof agreement` on their labels and read the CI, and `judgeproof labels-needed` to plan how many to collect.
- **Small samples with a rare label: the CI itself is unreliable.** At n = 25 the stronger/weaker CI contained the true value only 68% of the time, and 88.8% at n = 50, instead of 95%. In 3 of the 400 subsets of 25, neither the experts nor GPT-4 used the "weaker won" label, so kappa was undefined. Balanced labels stayed close to 95% even at n = 25. Rule of thumb: below about 100 labels with a label rarer than about 20%, treat the CI as optimistic.
- Coverage above 95% at n = 200–400 is expected here: the subsets are a large share (20–41%) of a finite pool of 984, so they vary less than fresh samples would. The widths are unaffected.
- Point estimates jump around at small n. For A/B labels, 95% of the n = 25 subsets gave kappa between 0.44 and 1.00; at n = 100, between 0.62 and 0.86.

## 6. By category and by turn

Majority vote, A/B labels. The flag rule is a judgement call:
- **"too few to say anything":** under 30 items, or a CI wider than 0.5.
- **"wide":** a CI wider than 0.25. That supports a rough level, not a ranking against neighbouring groups.
- **No disagreements:** a zero-width CI from a sample with no disagreements is flagged rather than trusted.

The last three columns give the like-for-like ceiling on items with 2+ votes. Chart: `charts/kappa_by_category.png` (binary and 3-class side by side).

| Group | Binary items | Kappa, binary (95% CI) | Flag | 3-class items | Kappa, 3 classes (95% CI) | Flag | Expert vs expert kappa, binary | GPT-4 vs each vote, same items | GPT-4 order-inconsistent |
|---|---|---|---|---|---|---|---|---|---|
| coding | 105 | 0.73 (0.59 to 0.86) | wide | 174 | 0.45 (0.34 to 0.55) | none | 0.83 (0.65 to 0.95) | 0.76 (0.59 to 0.89) | 18.3% |
| extraction | 124 | 0.80 (0.69 to 0.90) | none | 178 | 0.59 (0.49 to 0.69) | none | 0.74 (0.51 to 0.93) | 0.86 (0.74 to 0.95) | 13.3% |
| humanities | 153 | 0.76 (0.66 to 0.86) | none | 183 | 0.64 (0.54 to 0.73) | none | 0.58 (0.40 to 0.73) | 0.70 (0.56 to 0.82) | 12.6% |
| math | 79 | 0.87 (0.75 to 0.97) | none | 180 | 0.50 (0.40 to 0.60) | none | 0.88 (0.73 to 0.97) | 0.87 (0.70 to 1.00) | 20.3% |
| reasoning | 68 | 0.97 (0.90 to 1.00) | none | 175 | 0.53 (0.41 to 0.63) | none | 0.71 (0.47 to 0.88) | 0.81 (0.67 to 0.91) | 23.2% |
| roleplay | 164 | 0.67 (0.56 to 0.78) | none | 204 | 0.48 (0.39 to 0.58) | none | 0.37 (0.20 to 0.54) | 0.53 (0.38 to 0.67) | 13.1% |
| stem | 153 | 0.82 (0.72 to 0.91) | none | 188 | 0.59 (0.50 to 0.68) | none | 0.60 (0.44 to 0.76) | 0.72 (0.59 to 0.83) | 13.9% |
| writing | 138 | 0.52 (0.37 to 0.65) | wide | 169 | 0.42 (0.30 to 0.53) | none | 0.41 (0.21 to 0.59) | 0.32 (0.12 to 0.50) | 10.3% |
| turn 1 | 482 | 0.76 (0.70 to 0.81) | none | 721 | 0.55 (0.50 to 0.60) | none | 0.62 (0.52 to 0.71) | 0.68 (0.60 to 0.75) | 15.3% |
| turn 2 | 502 | 0.73 (0.67 to 0.79) | none | 730 | 0.54 (0.49 to 0.59) | none | 0.63 (0.54 to 0.73) | 0.68 (0.60 to 0.75) | 15.9% |

Raw agreement, binary: coding 86.7%, extraction 90.3%, humanities 88.2%, math 93.7%, reasoning 98.5%, roleplay 83.5%, stem 90.8%, writing 76.1%. With ties: 63.8%, 74.2%, 78.7%, 66.7%, 69.7%, 69.6%, 76.1%, 65.7%. Agreement and kappa CIs per group are in `results.json` under `6_by_group`.

What the table supports:
- **No category is "too few to say anything"** (68–164 binary items each). Two are "wide": writing and coding.
- **Writing is the clear low point:** kappa 0.52 (0.37–0.65), the only category whose CI sits below the overall 0.75. Experts disagree with each other there too (0.41). In no category can GPT-4 vs one expert be told apart from expert vs expert: all eight paired-difference CIs include zero, humanities only just (−0.004 to +0.26).
- **Reasoning's 0.97 is an artefact of dropping ties.** GPT-4's verdict was order-inconsistent on 23% of reasoning items, the most of any category. Those count as ties, so the binary set keeps only the easy reasoning items. With ties kept, reasoning is 0.53, mid-pack, and math drops from 0.87 to 0.50 the same way. Dropping ties flatters the judge most where it is least sure.
- **Turn makes no difference:** 0.76 vs 0.73 binary, 0.55 vs 0.54 with ties.
- **Category × turn** (16 cells, 31–83 binary items each, in `results.json`):
  - binary: 11 cells "wide", 4 unflagged, 1 with no disagreements;
  - with ties: all 16 "wide".
  - The no-disagreement cell is reasoning, turn 1: 37 binary items, all agreeing. The bootstrap gives a meaningless CI of 1.00 to 1.00; by the rule of three, the true disagreement rate could still be up to about 8%.
  - Splitting 1,451 items 16 ways is where per-slice numbers stop being rankable.

## 7. Position bias

The dataset has no separate verdicts for the two orders, only the combined label. So we can count order flips, but not their direction (toward the first or second answer). Nor can we separate full A↔B flips from a winner changing to a tie.

- **380 of 2,400 GPT-4 verdicts (15.8%)** changed when the two answers were swapped. By turn: 15.7% (turn 1), 16.0% (turn 2). By category: writing 9.0%, roleplay 13.7%, stem 13.7%, humanities 14.0%, extraction 15.0%, math 19.0%, coding 19.7%, reasoning 22.7%.
- **The flips are concentrated on close calls.** On the 255 matched items where GPT-4 flipped, the expert majority was "tie" 30.6% of the time and there was no majority 17.6% of the time. On items where it didn't flip, the figures were 15.4% and 9.9%. 35.2% of individual expert votes on flipped items were ties, vs 18.9% elsewhere.
- **Every verdict here already ran in both orders,** so these numbers are for a judge with order-swapping built in. A single-call judge would have turned these 15.8% into partly random A/B answers rather than ties.
- The paper's Table 2 (GPT-4 65% consistent) is a **different experiment** (two GPT-3.5 answers to the same first-turn question), so it isn't comparable with 15.8%.

## Sensitivity: choices that could change the headline

| Change (one at a time) | Items | Agreement (95% CI) | Kappa (95% CI) |
|---|---|---|---|
| Main: experts, majority, ties kept | 1,451 | 70.6% (68.4% to 72.9%) | 0.55 (0.51 to 0.58) |
| Main: experts, majority, binary | 984 | 87.4% (85.4% to 89.4%) | 0.75 (0.71 to 0.79) |
| Authors' votes added to humans, ties kept | 1,612 | 71.3% (69.2% to 73.4%) | 0.56 (0.52 to 0.59) |
| Authors' votes added to humans, binary | 1,078 | 88.4% (86.5% to 90.3%) | 0.77 (0.73 to 0.80) |
| Items with no majority counted as "tie" (instead of dropped), ties kept | 1,633 | 66.6% (64.4% to 69.0%) | 0.49 (0.46 to 0.53) |
| GPT-4 order-inconsistent items dropped, ties kept | 1,241 | 76.3% (74.1% to 78.6%) | 0.61 (0.57 to 0.65) |
| Per-vote instead of majority (from section 2), ties kept / binary | 1,633 / 1,111 | 65.8% / 84.6% | 0.48 / 0.69 |

The binary headline is stable: no-majority and inconsistent items can never be binary, and authors move it by +0.02. The **3-class** headline moves by up to ±0.06 in kappa and ±6 points in agreement depending on how split and inconsistent items are handled. Dropping split items (our main choice) flatters GPT-4 by about 4 points, because split items are the hard ones. If you quote a with-ties number, state the rule next to it.

## Caveats

1. **2023 models.** GPT-4 as of mid-2023 judging 2023 chat models (GPT-4, GPT-3.5-turbo, Claude-v1, Vicuna/Alpaca/LLaMA-13B) on 80 general questions. Today's judges, agents and tasks differ; treat the method as the takeaway, not the level.
2. **Pairwise preference, not pass/fail.** The labels say which of two answers is better, not whether one answer is acceptable. The stronger/weaker relabelling is our construction to mimic an imbalanced pass/fail label. It is not a pass/fail benchmark. Its ranking comes from the same expert votes (in-sample). Claude-v1 and GPT-3.5-turbo are nearly tied (65.3% vs 64.6%), so for that one pair "stronger" is arbitrary.
3. **Expert labels, not crowd or in-house labels.** 58 expert labelers (mostly graduate students, per the paper), each judging at least 20 questions. Crowd labels (e.g. Chatbot Arena) would be noisier. A startup's labels usually come from a few in-house people with a rubric, often one label per example, which is closer to the per-vote rows than to majority vote.
4. **GPT-4's verdicts already include order-swapping** (two calls per item, disagreements made ties). A cheaper single-call judge would likely do worse.
5. **Dropping ties flatters the judge**, most in the categories where it is least sure (see reasoning and math).
6. **Bootstrap CIs** resample items with all their votes. For per-vote and expert-pair numbers, votes on the same item are correlated, and item-level resampling accounts for that. Percentile CIs are known to under-cover at small n with rare labels (section 5).
7. **Inferred rule.** The paper's "Human-M" S2 filter is inferred from the published counts (section 3). Flag thresholds in section 6 are judgement calls, stated in `results.json`.

## What could not be computed

- **Direction of position bias** (toward the first vs the second answer), and full flips vs win↔tie changes. The dataset only releases the combined two-order verdict.
- **Paper's Table 2 position-bias figures**: a different experiment whose data isn't in this dataset.
- **Paper's "Human vs Human-M" cells** (e.g. 81%, n = 892): not attempted. They are not among the agreement figures this post needs, and the paper's exact recipe for them is not documented.
- **GPT-4 single-answer grading ("G4-Single")**: not in this dataset (the `gpt4_pair` split is pairwise only).

## Files

| File | What it is |
|---|---|
| `analysis.py` | Downloads the data (hash-checked), runs analyses 1–7 and the sensitivity checks, writes `results.json`, `example.csv` and `charts/`. MIT licence, author Woq |
| `judgeproof agreement` (in this repo's package) | Started as `judge_report.py` in this experiment: CSV with `id, human, judge` (+ optional `--group` column) → n, agreement, kappa with bootstrap CI, confusion matrix, per-label precision/recall, majority baseline, warnings. Needs only numpy |
| `example.csv` | The 984 binary MT-Bench items in `judgeproof agreement` format (`id, human, judge, category, turn`; labels A/B) |
| `results.json` | Every number above, plus CIs and confusion matrices not shown here |
| `charts/*.png` (1600 px wide) and `*.svg` | `confusion_binary`, `confusion_binary_stronger_weaker`, `kappa_ci_width_vs_labels`, `kappa_by_category`. No titles baked in |
| `requirements.txt` | Pinned versions |
| `data/` | Downloaded inputs (recreated by `analysis.py`; treat as untrusted) |

`judgeproof agreement example.csv --group category` reproduces section 6's binary point estimates exactly. Its CIs differ in the third decimal because it uses its own random seed. Point estimates were also cross-checked against scikit-learn's `cohen_kappa_score` and an independent Scott's-pi calculation; all matched to 4 decimals.

## Versions

Python 3.11.7 (macOS). numpy 2.4.6, pandas 3.1.1, pyarrow 26.0.1, matplotlib 3.11.2. Full pins, including transitive dependencies, are in `requirements.txt`. A full run takes about 15 seconds after the 1.4 MB download.

## Rerun

From the repository root:

```bash
cd examples/mt-bench
```

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -I analysis.py
```

```bash
.venv/bin/pip install judgeproof
```

```bash
.venv/bin/judgeproof agreement example.csv --group category
```

Options: `analysis.py --seed N --reps N --subsamples N --data DIR --out DIR`; `judgeproof agreement FILE [--group COL] [--reps N] [--seed N] [--json OUT]`.
