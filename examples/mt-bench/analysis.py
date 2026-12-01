# MIT License
#
# Copyright (c) 2026 Woq
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""
How to check your LLM judge against human labels: a worked example.

We compare GPT-4's pairwise verdicts on MT-Bench with the votes of 58 expert
human labelers (Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and
Chatbot Arena"). No API key is needed: both sets of votes are public.

    python -I analysis.py

downloads about 1.4 MB into data/ (checked against SHA-256 hashes), then writes
results.json, example.csv and the charts in charts/.

Data
  lmsys/mt_bench_human_judgments (CC-BY-4.0), Hugging Face, pinned revision
  FastChat MT-Bench question.jsonl (Apache-2.0), pinned commit

Terms used below
  item   one question + one pair of models + one turn (MT-Bench has 2 turns)
  A / B  the two models of a pair, in alphabetical order of their names
  vote   one verdict on an item: "A" (A's answer is better), "B", or "tie"
"""

import argparse
import hashlib
import itertools
import json
import platform
import sys
import urllib.request
import zlib
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

HF_REV = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
FASTCHAT_REV = "b494d0c6b4e7935f1764f8439e75da3e66beccc7"
HF = f"https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/{HF_REV}/data"
FILES = {
    "human.parquet": (
        f"{HF}/human-00000-of-00001-25f4910818759289.parquet",
        "4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769",
    ),
    "gpt4_pair.parquet": (
        f"{HF}/gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",
        "57068327ffb5f8fddb15fedbbfe40b26fe862da2326331e5cf64a42320a00e71",
    ),
    "question.jsonl": (
        f"https://raw.githubusercontent.com/lm-sys/FastChat/{FASTCHAT_REV}"
        "/fastchat/llm_judge/data/mt_bench/question.jsonl",
        "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    ),
}

LABELS3 = ("A", "tie", "B")  # 3-class: ties kept
LABELS2 = ("A", "B")  # binary: items where either side said "tie" are dropped
SAMPLE_SIZES = (25, 50, 100, 200, 400)  # plus "all" (analysis 5)

# Published agreement figures we try to reproduce (Zheng et al. 2023, arXiv
# 2306.05685v4, Table 5; "Human-M" from appendix Table 14). Values are
# (agreement %, number of votes). S1 = ties kept, S2 = ties dropped.
PAPER = {
    "turn 1": {
        "gpt4_vs_human": {"S1": (66, 1343), "S2": (85, 859)},
        "human_vs_human": {"S1": (63, 721), "S2": (81, 479)},
        "gpt4_vs_human_majority": {"S1": (67, 821), "S2": (85, 546)},
    },
    "turn 2": {
        "gpt4_vs_human": {"S1": (66, 1325), "S2": (85, 864)},
        "human_vs_human": {"S1": (67, 707), "S2": (82, 474)},
        "gpt4_vs_human_majority": {"S1": (68, 812), "S2": (85, 557)},
    },
}


# ---------------------------------------------------------------- download --

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(data_dir):
    """Fetch the three input files unless they are already present and intact."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = data_dir / name
        if path.exists() and sha256(path) == expected:
            continue
        print(f"downloading {name}")
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != expected:
            tmp.unlink()
            sys.exit(f"{name}: SHA-256 mismatch, refusing to use it")
        tmp.replace(path)


# ------------------------------------------------------------ load + match --

def load_votes(path):
    """One row per vote, with the pair put in alphabetical order (A < B).

    When the pair was shown the other way round, the winner is flipped, so
    "A" always means the alphabetically-first model won. GPT-4's verdicts in
    this dataset were already run in both orders by the MT-Bench authors;
    "tie (inconsistent)" means the two orders disagreed. We count that as a
    tie, as the paper does, and keep a flag for analysis 7.
    """
    df = pd.read_parquet(
        path, columns=["question_id", "model_a", "model_b", "winner", "judge", "turn"]
    )
    swapped = df["model_a"] > df["model_b"]
    out = pd.DataFrame({
        "question_id": df["question_id"].astype(int),
        "turn": df["turn"].astype(int),
        "A": np.where(swapped, df["model_b"], df["model_a"]),
        "B": np.where(swapped, df["model_a"], df["model_b"]),
        "judge": df["judge"].astype(str),
        "swapped": swapped,
        "inconsistent": df["winner"] == "tie (inconsistent)",
    })
    raw = df["winner"].map({
        "model_a": "A", "model_b": "B", "tie": "tie", "tie (inconsistent)": "tie",
    })
    if raw.isna().any():
        sys.exit(f"unexpected winner values: {sorted(df['winner'][raw.isna()].unique())}")
    flip = {"A": "B", "B": "A", "tie": "tie"}
    out["vote"] = [flip[v] if s else v for v, s in zip(raw, swapped)]
    return out


KEY = ["question_id", "A", "B", "turn"]


def majority(votes):
    """Most common vote, or None when two labels tie for most common."""
    top = Counter(votes).most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return top[0][0]


def build_items(human, gpt4, categories):
    """One row per item that has at least one human vote."""
    grouped = human.groupby(KEY, sort=True)["vote"].apply(list).rename("votes")
    items = grouped.reset_index()
    items["n_votes"] = items["votes"].str.len()
    items["majority"] = items["votes"].apply(majority)
    g = gpt4[KEY + ["vote", "inconsistent"]].rename(
        columns={"vote": "gpt4", "inconsistent": "gpt4_inconsistent"})
    items = items.merge(g, on=KEY, how="left", validate="one_to_one")
    items["category"] = items["question_id"].map(categories)
    return items


# ----------------------------------------------------------------- metrics --

def agreement(cm):
    """Share of comparisons where both sides gave the same label."""
    return np.trace(cm, axis1=-2, axis2=-1) / cm.sum(axis=(-2, -1))


def kappa(cm):
    """Cohen's kappa from a confusion matrix (rows: human, columns: judge).

    kappa = (observed agreement - chance agreement) / (1 - chance agreement),
    where chance agreement assumes each side labels at its own base rates.
    """
    cm = np.asarray(cm, dtype=float)
    n = cm.sum(axis=(-2, -1))
    p_obs = np.trace(cm, axis1=-2, axis2=-1) / n
    p_chance = (cm.sum(axis=-1) * cm.sum(axis=-2)).sum(axis=-1) / n**2
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (p_obs - p_chance) / (1 - p_chance)
    return np.where(np.isclose(p_chance, 1), np.nan, k)


def item_tables(rows, labels, drop_empty=True):
    """Stack one small confusion matrix per item: rows[i] lists (human, judge, weight)."""
    ix = {lab: i for i, lab in enumerate(labels)}
    t = np.zeros((len(rows), len(labels), len(labels)))
    for i, comparisons in enumerate(rows):
        for h, j, w in comparisons:
            if h in ix and j in ix:
                t[i, ix[h], ix[j]] += w
    return t[t.sum(axis=(1, 2)) > 0] if drop_empty else t


def rng_for(name, seed):
    """A separate, stable random stream per analysis, so results don't shift
    when another analysis is added or removed."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def summarise(tables, labels, name, args):
    """Point estimates plus a 95% percentile bootstrap CI.

    The bootstrap resamples ITEMS (with all their comparisons), not single
    votes, because votes on the same item are not independent.
    """
    rng = rng_for(name, args.seed)
    n_items = len(tables)
    cm = tables.sum(axis=0)
    weights = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=args.reps)
    boot = (weights @ tables.reshape(n_items, -1)).reshape(args.reps, *cm.shape)
    agr, kap = agreement(boot), kappa(boot)
    return {
        "n_comparisons": round(float(cm.sum()), 2),
        "n_items": int(n_items),
        "agreement": ci_dict(agreement(cm), agr),
        "kappa": ci_dict(kappa(cm), kap),
        "confusion": {
            "rows_human": list(labels),
            "cols_judge": list(labels),
            "matrix": np.round(cm, 2).tolist(),
        },
    }


def ci_dict(point, boot):
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {
        "value": round(float(point), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "undefined_resamples": int(np.isnan(boot).sum()),
    }


def paired_difference(t_judge, t_human, name, args, recall_index=None):
    """Kappa and agreement of (GPT-4 vs a human) minus (human vs human) on the
    SAME items, with one shared set of bootstrap weights, so the CI is for the
    difference itself. Both tables must list the same items in the same order.
    With recall_index, also: when a human gives that label, how often does
    the other side (GPT-4, or a second human) give it too?"""
    rng = rng_for(name, args.seed)
    n = len(t_judge)
    w = rng.multinomial(n, np.full(n, 1 / n), size=args.reps)
    boot = [(w @ t.reshape(n, -1)).reshape(args.reps, *t.shape[1:]) for t in (t_judge, t_human)]
    full = [t.sum(axis=0) for t in (t_judge, t_human)]
    out = {
        "kappa_difference": ci_dict(kappa(full[0]) - kappa(full[1]), kappa(boot[0]) - kappa(boot[1])),
        "agreement_difference": ci_dict(agreement(full[0]) - agreement(full[1]),
                                        agreement(boot[0]) - agreement(boot[1])),
    }
    if recall_index is not None:
        i = recall_index

        def recall(cm):
            return cm[..., i, i] / cm[..., i, :].sum(axis=-1)

        out["recall"] = {
            "label": i,
            "gpt4": ci_dict(recall(full[0]), recall(boot[0])),
            "second_human": ci_dict(recall(full[1]), recall(boot[1])),
            "gpt4_minus_human": ci_dict(recall(full[0]) - recall(full[1]), recall(boot[0]) - recall(boot[1])),
        }
    return out


def precision_recall(cm, labels):
    cm = np.asarray(cm, dtype=float)
    out = {}
    for i, lab in enumerate(labels):
        col, row = cm[:, i].sum(), cm[i, :].sum()
        out[lab] = {
            "precision": round(cm[i, i] / col, 4) if col else None,
            "recall": round(cm[i, i] / row, 4) if row else None,
            "human_count": int(row),
            "judge_count": int(col),
        }
    return out


# ------------------------------------------------------- comparison builders --

def gpt4_vs_majority(items, labels):
    """GPT-4 vs the human majority vote: one comparison per item."""
    rows = [[(m, g, 1.0)] for m, g in zip(items["majority"], items["gpt4"]) if isinstance(m, str)]
    return item_tables(rows, labels)


def gpt4_vs_each_vote(items, labels, drop_empty=True):
    """GPT-4 vs every human vote: items with more votes count more."""
    rows = [[(v, g, 1.0) for v in votes] for votes, g in zip(items["votes"], items["gpt4"])]
    return item_tables(rows, labels, drop_empty)


def human_vs_human(items, labels, drop_empty=True):
    """Every pair of human votes on the same item. Humans are interchangeable,
    so each pair goes in both cells (a,b) and (b,a) with weight 1/2; kappa on
    this symmetric table is the two-rater Fleiss/Scott form."""
    rows = []
    for votes in items["votes"]:
        rows.append([
            c for a, b in itertools.combinations(votes, 2)
            if a in labels and b in labels
            for c in ((a, b, 0.5), (b, a, 0.5))
        ])
    return item_tables(rows, labels, drop_empty)


def binary_items(items):
    """Items where the human majority and GPT-4 both picked a winner."""
    return items[items["majority"].isin(LABELS2) & items["gpt4"].isin(LABELS2)]


# --------------------------------------------------------------- analyses --

def analysis_1_matching(raw_human, human, gpt4, items, all_items):
    experts = raw_human[raw_human["judge"].str.startswith("expert_")]
    authors = raw_human[raw_human["judge"].str.startswith("author_")]
    n_dupes = len(experts) - len(human)
    multi = items[items["n_votes"] >= 2]
    return {
        "human_votes_total": len(raw_human),
        "expert_votes": len(experts),
        "expert_labelers": int(experts["judge"].nunique()),
        "author_votes_excluded": len(authors),
        "authors": int(authors["judge"].nunique()),
        "duplicate_expert_votes_dropped": int(n_dupes),
        "expert_votes_used": len(human),
        "human_votes_flipped_to_alphabetical_order": int(human["swapped"].sum()),
        "gpt4_verdicts_total": len(gpt4),
        "gpt4_verdicts_flipped_to_alphabetical_order": int(gpt4["swapped"].sum()),
        "items_with_gpt4_verdict": int(gpt4.groupby(KEY).ngroups),
        "items_with_expert_vote": len(items),
        "items_with_expert_vote_and_gpt4": int(items["gpt4"].notna().sum()),
        "items_with_any_human_vote_incl_authors": len(all_items),
        "votes_per_item": {int(k): int(v) for k, v in items["n_votes"].value_counts().sort_index().items()},
        "items_with_2plus_votes": len(multi),
        "items_with_majority": int(items["majority"].notna().sum()),
        "items_without_majority": int(items["majority"].isna().sum()),
        "items_by_majority_label": {str(k): int(v) for k, v in items["majority"].value_counts().items()},
        "binary_items": len(binary_items(items)),
    }


def analysis_2_gpt4_vs_human(items, args):
    out = {}
    for name, labels in (("three_class", LABELS3), ("binary", LABELS2)):
        maj = summarise(gpt4_vs_majority(items, labels), labels, f"a2-maj-{name}", args)
        if name == "binary":
            maj["per_class"] = precision_recall(maj["confusion"]["matrix"], labels)
        out[name] = {
            "vs_majority": maj,
            "vs_each_vote": summarise(gpt4_vs_each_vote(items, labels), labels, f"a2-vote-{name}", args),
        }
    return out


def ceiling(items, labels, name, args, recall_of=None):
    """Human vs human on items with 2+ votes, and GPT-4 vs each of those same
    votes, so the comparison with the human ceiling is like-for-like."""
    multi = items[items["n_votes"] >= 2]
    diff = paired_difference(gpt4_vs_each_vote(multi, labels, drop_empty=False),
                             human_vs_human(multi, labels, drop_empty=False), f"{name}-diff", args,
                             recall_index=labels.index(recall_of) if recall_of else None)
    if recall_of:
        diff["recall"]["label"] = recall_of
    return {
        "human_vs_human": summarise(human_vs_human(multi, labels), labels, f"{name}-hh", args),
        "gpt4_vs_each_vote_same_items": summarise(gpt4_vs_each_vote(multi, labels), labels, f"{name}-gh", args),
        "gpt4_minus_human": diff,
    }


def analysis_3_human_ceiling(items, args):
    out = {"items_with_2plus_votes": int((items["n_votes"] >= 2).sum())}
    for name, labels in (("three_class", LABELS3), ("binary", LABELS2)):
        out[name] = ceiling(items, labels, f"a3-{name}", args)
    return out


def top_labels(votes):
    """All labels that share the highest vote count."""
    top = Counter(votes).most_common()
    return sorted(lab for lab, c in top if c == top[0][1])


def reproduce_paper(raw_expert_votes, gpt4):
    """The paper's exact recipe (FastChat compute_agreement.py, commit b2f187c):
    expert votes only (no de-duplication), every vote compared with GPT-4,
    every pair of expert votes compared with each other; S1 keeps ties
    (inconsistent GPT-4 verdicts count as ties), S2 drops any comparison
    where either side said tie. Agreement for the majority vote ("Human-M")
    gives half credit when the humans are evenly split."""
    votes = raw_expert_votes.groupby(KEY)["vote"].apply(list)
    g = gpt4.set_index(KEY)["vote"]
    out = {}
    for turn in (1, 2):
        v_t = votes[votes.index.get_level_values("turn") == turn]
        res = {}
        for setup, keep in (("S1", {"A", "B", "tie"}), ("S2", {"A", "B"})):
            gh = [g[k] == v for k, vs in v_t.items() for v in vs if g[k] in keep and v in keep]
            hh = [a == b for vs in v_t for a, b in itertools.combinations(vs, 2)
                  if a in keep and b in keep]
            hm = []
            for k, vs in v_t.items():
                if g[k] not in keep:
                    continue
                if setup == "S2":
                    # Not in FastChat's script; inferred because it is the rule
                    # that reproduces the paper's counts AND percentages: drop
                    # items whose expert majority is only "tie", then score
                    # GPT-4 against the majority of the non-tie votes.
                    if top_labels(vs) == ["tie"]:
                        continue
                    vs = [v for v in vs if v in keep]
                winners = top_labels(vs)
                hm.append((g[k] in winners) / len(winners))
            for name, xs in (("gpt4_vs_human", gh), ("human_vs_human", hh),
                             ("gpt4_vs_human_majority", hm)):
                paper_pct, paper_n = PAPER[f"turn {turn}"][name][setup]
                ours = float(np.mean(xs))
                res.setdefault(name, {})[setup] = {
                    "ours": round(ours, 4), "ours_n": len(xs),
                    "paper_pct": paper_pct, "paper_n": paper_n,
                    "pct_matches": round(100 * ours) == paper_pct,
                    "n_matches": len(xs) == paper_n,
                }
        out[f"turn {turn}"] = res
    return out


def stronger_model_ranking(human):
    """Rank models by their win rate in the expert votes (tie = half a win).
    Used only to re-label pairs as 'stronger model won' / 'weaker model won'."""
    score, games = Counter(), Counter()
    for a, b, v in zip(human["A"], human["B"], human["vote"]):
        games[a] += 1
        games[b] += 1
        if v == "tie":
            score[a] += 0.5
            score[b] += 0.5
        else:
            score[a if v == "A" else b] += 1
    rate = {m: score[m] / games[m] for m in games}
    return dict(sorted(rate.items(), key=lambda kv: -kv[1]))


def to_stronger_framing(items, ranking):
    """Relabel A/B as S (stronger model won) / W (weaker model won)."""
    rank = {m: i for i, m in enumerate(ranking)}
    a_stronger = items["A"].map(rank) < items["B"].map(rank)

    def relabel(label, a_is_stronger):
        if not isinstance(label, str) or label == "tie":
            return label
        return "S" if (label == "A") == a_is_stronger else "W"

    out = items.copy()
    out["majority"] = [relabel(m, s) for m, s in zip(items["majority"], a_stronger)]
    out["gpt4"] = [relabel(g, s) for g, s in zip(items["gpt4"], a_stronger)]
    out["votes"] = [[relabel(v, s) for v in vs] for vs, s in zip(items["votes"], a_stronger)]
    return out


def baseline(cm_rows_human):
    """A judge that always outputs the most common human label."""
    counts = np.asarray(cm_rows_human).sum(axis=1)
    cm = np.zeros((len(counts), len(counts)))
    cm[:, int(np.argmax(counts))] = counts
    return {"agreement": round(float(agreement(cm)), 4), "kappa": round(float(np.nan_to_num(kappa(cm))), 4)}


def analysis_4_accuracy_trap(items, ranking, args):
    out = {"A_B_framing": {}, "stronger_model_framing": {"ranking_by_expert_win_rate":
                                                         {m: round(r, 4) for m, r in ranking.items()}}}
    for name, labels in (("three_class", LABELS3), ("binary", LABELS2)):
        cm = gpt4_vs_majority(items, labels).sum(axis=0)
        out["A_B_framing"][name] = {
            "majority_class_baseline": baseline(cm),
            "gpt4": {"agreement": round(float(agreement(cm)), 4), "kappa": round(float(kappa(cm)), 4)},
        }
    strong = to_stronger_framing(items, ranking)
    for name, labels in (("three_class", ("S", "tie", "W")), ("binary", ("S", "W"))):
        res = summarise(gpt4_vs_majority(strong, labels), labels, f"a4-strong-{name}", args)
        res["majority_class_baseline"] = baseline(res["confusion"]["matrix"])
        res["human_label_shares"] = {
            lab: round(float(np.asarray(res["confusion"]["matrix"])[i].sum() / res["n_comparisons"]), 4)
            for i, lab in enumerate(labels)}
        if name == "binary":
            res["per_class"] = precision_recall(res["confusion"]["matrix"], labels)
        # "W" = the weaker model won (an upset): the rare label, like "fail" in a pass/fail eval
        res["ceiling"] = ceiling(strong, labels, f"a4-strong-{name}", args, recall_of="W")
        out["stronger_model_framing"][name] = res
    # Is the low upset recall just GPT-4 favouring its own answers? Split the
    # binary items by whether GPT-4 (the model) is one of the pair.
    split = {}
    b = strong[strong["majority"].isin(("S", "W")) & strong["gpt4"].isin(("S", "W"))]
    has_gpt4 = (b["A"] == "gpt-4") | (b["B"] == "gpt-4")
    for part, df in (("pairs_with_gpt4", b[has_gpt4]), ("pairs_without_gpt4", b[~has_gpt4])):
        r = summarise(gpt4_vs_majority(df, ("S", "W")), ("S", "W"), f"a4-split-{part}", args)
        cm = np.asarray(r["confusion"]["matrix"])
        rng = rng_for(f"a4-split-recall-{part}", args.seed)
        w_items = df[df["majority"] == "W"]
        hits = (w_items["gpt4"] == "W").to_numpy()
        boot = hits[rng.integers(0, len(hits), size=(args.reps, len(hits)))].mean(axis=1)
        split[part] = {
            "n_items": r["n_items"],
            "agreement": r["agreement"]["value"],
            "kappa": r["kappa"],
            "expert_upsets": int(cm[1].sum()),
            "gpt4_agrees_on_upsets": int(cm[1, 1]),
            "upset_recall": ci_dict(hits.mean(), boot),
            "gpt4_picks_stronger_share": round(float(cm[:, 0].sum() / cm.sum()), 4),
            "experts_pick_stronger_share": round(float(cm[0].sum() / cm.sum()), 4),
        }
    out["stronger_model_framing"]["binary_by_gpt4_in_pair"] = split
    return out, strong


def analysis_5_labels_needed(items, strong_items, args):
    """How wide is the 95% CI on kappa if you only have n labelled items?

    From the binary items we draw `subsamples` random subsets of size n
    (without replacement), bootstrap a 95% CI for kappa on each, and report
    the median width. We also check the CI is honest: how often it contains
    the kappa of the full pool, and the spread of the point estimates.
    """
    out = {}
    for framing, df, labels in (("A_B_framing", items, LABELS2),
                                ("stronger_model_framing", strong_items, ("S", "W"))):
        b = df[df["majority"].isin(labels) & df["gpt4"].isin(labels)]
        h = (b["majority"] == labels[1]).to_numpy().astype(int)
        j = (b["gpt4"] == labels[1]).to_numpy().astype(int)
        codes = 2 * h + j  # 0: both labels[0], 1: human 0 judge 1, 2: human 1 judge 0, 3: both 1
        full_cm = np.bincount(codes, minlength=4).reshape(2, 2)
        full_kappa = float(kappa(full_cm))
        rng = rng_for(f"a5-{framing}", args.seed)
        rows = []
        for n in [*SAMPLE_SIZES, len(codes)]:
            n_sub = 1 if n == len(codes) else args.subsamples
            widths, points, covered, undefined, no_ci = [], [], 0, 0, 0
            for _ in range(n_sub):
                sub = rng.choice(codes, size=n, replace=False)
                boot = sub[rng.integers(0, n, size=(args.reps, n))]
                cms = np.stack([(boot == c).sum(axis=1) for c in range(4)], axis=-1).reshape(-1, 2, 2)
                ks = kappa(cms)
                undefined += int(np.isnan(ks).sum())
                if np.isnan(ks).all():  # e.g. no minority label at all in this subset
                    no_ci += 1
                    lo = hi = np.nan
                else:
                    lo, hi = np.nanpercentile(ks, [2.5, 97.5])
                widths.append(hi - lo)
                points.append(float(kappa(np.bincount(sub, minlength=4).reshape(2, 2))))
                covered += lo <= full_kappa <= hi
            pts = np.array(points)
            rows.append({
                "n": int(n),
                "is_full_pool": n == len(codes),
                "subsamples": n_sub,
                "median_ci_width": round(float(np.nanmedian(widths)), 4),
                "ci_width_iqr": [round(float(x), 4) for x in np.nanpercentile(widths, [25, 75])],
                "subsamples_with_no_ci": no_ci,
                "point_kappa_2_5_to_97_5_pct": [round(float(x), 4) for x in np.nanpercentile(pts, [2.5, 97.5])],
                # counts subsets with no CI as misses
                "share_of_cis_containing_full_pool_kappa": round(covered / n_sub, 4),
                "subsamples_with_undefined_point_kappa": int(np.isnan(pts).sum()),
                "undefined_bootstrap_resamples_share": round(undefined / (n_sub * args.reps), 6),
            })
        # CI width shrinks roughly like c / sqrt(n); estimate c from n >= 100.
        c = float(np.median([r["median_ci_width"] * np.sqrt(r["n"]) for r in rows
                             if 100 <= r["n"] and not r["is_full_pool"]]))
        out[framing] = {
            "pool_size": int(len(codes)),
            "pool_kappa": round(full_kappa, 4),
            "pool_agreement": round(float(agreement(full_cm)), 4),
            "minority_class_share_human": round(float(min(h.mean(), 1 - h.mean())), 4),
            "by_n": rows,
            "width_times_sqrt_n": round(c, 3),
            "n_for_ci_width_0_2": int(np.ceil((c / 0.2) ** 2)),
            "n_for_ci_width_0_1": int(np.ceil((c / 0.1) ** 2)),
        }
    return out


def flag(block, too_few=30, unusable=0.5, wide=0.25):
    """How much can a group's kappa CI support? Thresholds are judgement calls:
    'too few to say anything': under 30 items or a CI wider than 0.5 (worse
    than about +/-0.25, spanning two or more of the usual kappa bands);
    'wide': CI wider than 0.25, enough to say roughly how good the judge is
    but not to rank the group against its neighbours. A CI of zero width
    means the sample had no disagreements; the bootstrap cannot show any
    uncertainty then, so it is flagged rather than trusted."""
    lo, hi = block["kappa"]["ci95"]
    if block["n_items"] < too_few or hi - lo > unusable:
        return "too few to say anything"
    if hi - lo == 0:
        return "no disagreements in sample: bootstrap CI not informative"
    if hi - lo > wide:
        return "wide"
    return None


def analysis_6_groups(items, args):
    """Agreement and kappa per category, per turn, and per category x turn
    (to show where n gets too small). Each group also gets the human
    ceiling: expert vs expert, and GPT-4 vs each vote on those same items."""
    out = {"flag_rule": " ".join(flag.__doc__.split("Thresholds are judgement calls:")[1].split())}
    for col in ("category", "turn", ["category", "turn"]):
        res = {}
        for key, g in items.groupby(col, sort=True):
            key = "/".join(map(str, key)) if isinstance(key, tuple) else str(key)
            r = {}
            for name, labels in (("three_class", LABELS3), ("binary", LABELS2)):
                r[name] = summarise(gpt4_vs_majority(g, labels), labels, f"a6-{key}-{name}", args)
                r[name]["flag"] = flag(r[name])
                if isinstance(col, str):
                    c = ceiling(g, labels, f"a6-{key}-{name}", args)
                    for part in ("human_vs_human", "gpt4_vs_each_vote_same_items"):
                        c[part].pop("confusion")
                    r[name]["ceiling"] = c
            r["gpt4_inconsistent_share"] = round(float(g["gpt4_inconsistent"].mean()), 4)
            r["items"] = len(g)
            res[key] = r
        out["by_" + ("_x_".join(col) if isinstance(col, list) else col)] = res
    return out


def analysis_7_position(gpt4, items, categories):
    """The MT-Bench authors ran GPT-4 on every pair in both orders. When the
    two runs disagreed, the released label is "tie (inconsistent)". The data
    does not say what each run said, so we can count order flips but not
    their direction, nor split full flips from win-vs-tie changes."""
    g = gpt4.copy()
    g["category"] = g["question_id"].map(categories)
    inc = items[items["gpt4_inconsistent"]]
    con = items[~items["gpt4_inconsistent"]]

    def shares(s):
        c = s.value_counts()
        return {str(k): round(float(v / c.sum()), 4) for k, v in c.items()}

    return {
        "gpt4_verdicts": len(g),
        "order_inconsistent": int(g["inconsistent"].sum()),
        "order_inconsistent_share": round(float(g["inconsistent"].mean()), 4),
        "gpt4_label_counts": {"consistent A or B": int((~g["inconsistent"] & (g["vote"] != "tie")).sum()),
                              "consistent tie": int((~g["inconsistent"] & (g["vote"] == "tie")).sum()),
                              "inconsistent": int(g["inconsistent"].sum())},
        "by_turn": {int(k): round(float(v), 4) for k, v in g.groupby("turn")["inconsistent"].mean().items()},
        "by_category": {k: round(float(v), 4) for k, v in g.groupby("category")["inconsistent"].mean().sort_values().items()},
        "matched_items_inconsistent": len(inc),
        "expert_majority_on_inconsistent_items": shares(inc["majority"].fillna("no majority")),
        "expert_majority_on_consistent_items": shares(con["majority"].fillna("no majority")),
        "expert_votes_on_inconsistent_items": shares(inc["votes"].explode()),
        "expert_votes_on_consistent_items": shares(con["votes"].explode()),
    }


def sensitivity(items, items_with_authors, args):
    """Choices that could move the headline, each changed one at a time."""
    def headline(df, name):
        return {lab: summarise(gpt4_vs_majority(df, labels), labels, f"sens-{name}-{lab}", args)
                for lab, labels in (("three_class", LABELS3), ("binary", LABELS2))}

    def strip(d):
        return {k: {m: v[m] for m in ("n_items", "agreement", "kappa")} for k, v in d.items()}

    split_as_tie = items.copy()
    split_as_tie["majority"] = split_as_tie["majority"].fillna("tie")
    consistent_only = items[~items["gpt4_inconsistent"]]

    # Orientation-free kappa: count every item once as (A,B) and once as (B,A).
    mirror = {"A": "B", "B": "A", "tie": "tie"}
    sym = {}
    for lab, labels in (("three_class", LABELS3), ("binary", LABELS2)):
        rows = [[(m, g, 0.5), (mirror[m], mirror[g], 0.5)]
                for m, g in zip(items["majority"], items["gpt4"]) if isinstance(m, str)]
        sym[lab] = round(float(kappa(item_tables(rows, labels).sum(axis=0))), 4)

    return {
        "authors_included_as_humans": strip(headline(items_with_authors, "authors")),
        "no_majority_counted_as_tie": strip(headline(split_as_tie, "split")),
        "gpt4_inconsistent_items_dropped": strip(headline(consistent_only, "consistent")),
        "orientation_free_kappa": sym,
    }


# ----------------------------------------------------------------- charts --

INK, INK_2, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"


def style(plt):
    plt.rcParams.update({
        "font.size": 12, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "none", "figure.facecolor": "white",
    })


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=200)  # 8 in x 200 dpi = 1600 px wide
    fig.savefig(out_dir / f"{name}.svg")


def chart_confusion(plt, cm, labels, xlabel, ylabel, out_dir, name):
    from matplotlib.colors import LinearSegmentedColormap
    cm = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 6.4), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("one_hue", ["#f3f7fd", "#1c5aa6"])
    row_share = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(row_share, cmap=cmap, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.0f}\n{row_share[i, j]:.0%} of row", ha="center", va="center",
                    color="white" if row_share[i, j] > 0.5 else INK, fontsize=14)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=4)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out_dir, name)
    plt.close(fig)


def chart_ci_width(plt, a5, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    series = (("A_B_framing", BLUE, "A/B labels (balanced classes)"),
              ("stronger_model_framing", ORANGE, "stronger/weaker labels (imbalanced)"))
    ax.axhline(0.2, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(26, 0.21, "CI width 0.2 (about ±0.1)", color=INK_2, fontsize=10, va="bottom")
    for (key, color, label), nudge in zip(series, (0.97, 1.03)):
        rows = a5[key]["by_n"]
        n = [r["n"] * nudge for r in rows]  # nudge so the two IQR bars don't overlap
        w = [r["median_ci_width"] for r in rows]
        lo = [r["ci_width_iqr"][0] for r in rows]
        hi = [r["ci_width_iqr"][1] for r in rows]
        ax.vlines(n, lo, hi, color=color, lw=2, alpha=0.5)
        ax.plot(n, w, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=label)
        ax.annotate(f"n={rows[-1]['n']} (all)", (n[-1], w[-1]), xytext=(6, -2), textcoords="offset points",
                    color=INK_2, fontsize=10, va="center")
    ax.set_xscale("log")
    ticks = list(SAMPLE_SIZES)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(20, 1400)
    ax.set_ylim(0, None)
    ax.set_xlabel("Labelled items (log scale)")
    ax.set_ylabel("Width of 95% CI for Cohen's kappa\n(median over subsamples; bar = IQR)")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    save(fig, out_dir, "kappa_ci_width_vs_labels")
    plt.close(fig)


def chart_by_category(plt, a6, overall, out_dir):
    """Binary kappa (ties dropped) next to 3-class kappa (ties kept): dropping
    ties flatters categories where GPT-4 was often unsure (e.g. reasoning)."""
    cats = sorted(a6["by_category"].items(), key=lambda kv: kv[1]["binary"]["kappa"]["value"])
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    series = (("binary", BLUE, "ties excluded (binary)", 0.17),
              ("three_class", ORANGE, "ties kept (3 classes)", -0.17))
    for key, color, label, dy in series:
        ax.axvline(overall[key], color=color, lw=1, ls=(0, (4, 3)), alpha=0.8)
        for y, (_, r) in enumerate(cats):
            k = r[key]["kappa"]
            ax.hlines(y + dy, *k["ci95"], color=color, lw=2)
            ax.plot(k["value"], y + dy, "o", color=color, ms=8, mec="white", mew=2,
                    label=label if y == 0 else None)
    ax.set_yticks(range(len(cats)), [
        f"{n} (n={r['binary']['n_items']} / {r['three_class']['n_items']})" for n, r in cats])
    ax.set_xlim(0, 1.03)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlabel("Cohen's kappa, GPT-4 vs expert majority, with 95% CI\n"
                  "(dashed lines: all categories; n = binary / 3-class items)")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
    save(fig, out_dir, "kappa_by_category")
    plt.close(fig)


# ------------------------------------------------------------ blog charts --
# Optional (--blog-charts): dark, large-type versions of three charts for
# woq.si, written to charts/blog/. Same pixel sizes as the default charts,
# but type is about 2.5x larger so it stays legible on a phone.
# The default charts above are not affected.

SURFACE, TEXT, TEXT_2, AXIS, GRID_DARK = "#111412", "#e6e8e6", "#c4c8c4", "#6b706c", "#2a2f2b"
BLUE_DARK, ORANGE_DARK = "#3987e5", "#d95926"  # dark-mode steps; pass CVD and 3:1 checks on SURFACE

BLOG_RC = {
    "font.size": 20, "axes.labelsize": 20, "xtick.labelsize": 19, "ytick.labelsize": 19,
    "legend.fontsize": 18, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": AXIS,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
    "axes.spines.right": False, "svg.fonttype": "none",
    "svg.hashsalt": "woq-judge-vs-human",  # stable element ids, so SVGs are byte-reproducible
}


def save_blog(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=200, metadata={"Software": None})
    fig.savefig(out_dir / f"{name}.svg", metadata={"Date": None, "Creator": None})


def contrast(hex1, hex2):
    """WCAG contrast ratio between two colours."""
    def lum(h):
        rgb = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    hi, lo = sorted((lum(hex1), lum(hex2)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def blog_confusion(plt, cm, labels, out_dir, name):
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    cm = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 6.4), layout="constrained")
    # One hue, dark to mid blue; kept dark enough that light text clears 4.5:1 on every cell.
    cmap = LinearSegmentedColormap.from_list("one_hue_dark", ["#1f2b3a", "#2a62aa"])
    share = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell = to_hex(cmap(share[i, j]))
            ink = max((TEXT, SURFACE), key=lambda c: contrast(c, cell))
            if contrast(ink, cell) < 4.5:
                sys.exit(f"blog chart {name}: cell text contrast below 4.5:1")
            ax.text(j, i - 0.07, f"{cm[i, j]:.0f}", ha="center", va="center", color=ink, fontsize=34)
            ax.text(j, i + 0.17, f"{share[i, j]:.0%} of row", ha="center", va="center", color=ink, fontsize=19)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("GPT-4 verdict")
    ax.set_ylabel("Expert majority vote")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=SURFACE, lw=6)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save_blog(fig, out_dir, name)
    plt.close(fig)


def blog_ci_width(plt, a5, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    series = (("A_B_framing", BLUE_DARK, "A/B labels (balanced)"),
              ("stronger_model_framing", ORANGE_DARK, "stronger/weaker (15% minority)"))
    ax.axhline(0.2, color=TEXT_2, lw=1.5, ls=(0, (4, 3)))
    ax.text(22, 0.215, "width 0.2 = ±0.1", color=TEXT_2, fontsize=17, va="bottom")
    for (key, color, label), nudge in zip(series, (0.97, 1.03)):
        rows = a5[key]["by_n"]
        n = [r["n"] * nudge for r in rows]
        ax.vlines(n, [r["ci_width_iqr"][0] for r in rows], [r["ci_width_iqr"][1] for r in rows],
                  color=color, lw=3, alpha=0.7)
        ax.plot(n, [r["median_ci_width"] for r in rows], color=color, lw=3, marker="o", ms=11,
                mec=SURFACE, mew=2.5, label=label)
    ax.set_xscale("log")
    ticks = [*SAMPLE_SIZES, a5["A_B_framing"]["by_n"][-1]["n"]]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(20, 1250)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Labelled items (log scale)")
    ax.set_ylabel("95% CI width for kappa")
    ax.grid(axis="y", color=GRID_DARK, lw=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)
    save_blog(fig, out_dir, "kappa_ci_width_vs_labels")
    plt.close(fig)


def blog_by_category(plt, a6, overall, out_dir):
    from matplotlib.lines import Line2D
    cats = sorted(a6["by_category"].items(), key=lambda kv: kv[1]["binary"]["kappa"]["value"])
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    series = (("binary", BLUE_DARK, "ties dropped", 0.19), ("three_class", ORANGE_DARK, "ties kept", -0.19))
    for key, color, label, dy in series:
        ax.axvline(overall[key], color=color, lw=1.5, ls=(0, (4, 3)), alpha=0.9)
        for y, (_, r) in enumerate(cats):
            k = r[key]["kappa"]
            ax.hlines(y + dy, *k["ci95"], color=color, lw=3)
            ax.plot(k["value"], y + dy, "o", color=color, ms=11, mec=SURFACE, mew=2.5)
    for y, (_, r) in enumerate(cats):  # binary item counts: small n is part of the story
        ax.text(0.015, y + 0.19, f"n={r['binary']['n_items']}", color=TEXT_2, fontsize=16, va="center")
    ax.set_yticks(range(len(cats)), [name for name, _ in cats])
    ax.set_xlim(0, 1.03)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlabel("Kappa, GPT-4 vs expert majority (95% CI)")
    ax.grid(axis="x", color=GRID_DARK, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], color=c, lw=3, marker="o", ms=11, mec=SURFACE, mew=2.5, label=lab)
               for _, c, lab, _ in series]
    handles.append(Line2D([], [], color=TEXT_2, lw=1.5, ls=(0, (4, 3)), label="overall"))
    ax.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0),
              ncols=3, handlelength=1.3, columnspacing=0.9, handletextpad=0.5, borderaxespad=0.2)
    save_blog(fig, out_dir, "kappa_by_category")
    plt.close(fig)


def blog_charts(plt, results, out_dir):
    with plt.rc_context(BLOG_RC):
        a4b = results["4_accuracy_trap"]["stronger_model_framing"]["binary"]
        blog_confusion(plt, a4b["confusion"]["matrix"], ["stronger\nmodel won", "weaker\nmodel won"],
                       out_dir, "confusion_binary_stronger_weaker")
        blog_ci_width(plt, results["5_labels_needed"], out_dir)
        a2 = results["2_gpt4_vs_human"]
        blog_by_category(plt, results["6_by_group"],
                         {k: a2[k]["vs_majority"]["kappa"]["value"] for k in ("binary", "three_class")}, out_dir)


# ------------------------------------------------------------------- main --

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--reps", type=int, default=2000, help="bootstrap resamples per CI")
    p.add_argument("--subsamples", type=int, default=400, help="random subsets per n in analysis 5")
    p.add_argument("--blog-charts", action="store_true",
                   help="also write dark, large-type copies of three charts to charts/blog/")
    args = p.parse_args()

    download(args.data)
    categories = {int(q["question_id"]): q["category"]
                  for q in map(json.loads, (args.data / "question.jsonl").read_text().splitlines())}
    raw_human = load_votes(args.data / "human.parquet")
    gpt4 = load_votes(args.data / "gpt4_pair.parquet")

    # Humans = the 58 expert labelers, as in the paper. The 7 paper authors'
    # votes are kept out (they are a sensitivity check). One expert voted on
    # the same item twice (once in each order); we keep their first vote.
    raw_expert = raw_human[raw_human["judge"].str.startswith("expert_")]
    human = raw_expert.drop_duplicates(KEY + ["judge"], keep="first")
    items = build_items(human, gpt4, categories)
    all_items = build_items(raw_human.drop_duplicates(KEY + ["judge"]), gpt4, categories)

    results = {
        "about": {
            "dataset": f"lmsys/mt_bench_human_judgments @ {HF_REV}",
            "questions": f"lm-sys/FastChat fastchat/llm_judge/data/mt_bench/question.jsonl @ {FASTCHAT_REV}",
            "seed": args.seed, "bootstrap_reps": args.reps, "subsamples": args.subsamples,
            "ci_method": "95% percentile bootstrap, resampling items",
            "python": platform.python_version(),
            "packages": {pkg: version(pkg) for pkg in ("numpy", "pandas", "pyarrow", "matplotlib")},
        },
    }
    print("1 matching"); results["1_matching"] = analysis_1_matching(raw_human, human, gpt4, items, all_items)
    print("2 gpt-4 vs human"); results["2_gpt4_vs_human"] = analysis_2_gpt4_vs_human(items, args)
    print("3 human ceiling"); results["3_human_vs_human"] = analysis_3_human_ceiling(items, args)
    results["3_human_vs_human"]["paper_reproduction"] = reproduce_paper(raw_expert, gpt4)
    print("4 accuracy trap")
    ranking = stronger_model_ranking(human)
    results["4_accuracy_trap"], strong = analysis_4_accuracy_trap(items, ranking, args)
    print("5 labels needed (slowest step)"); results["5_labels_needed"] = analysis_5_labels_needed(items, strong, args)
    print("6 groups"); results["6_by_group"] = analysis_6_groups(items, args)
    print("7 position"); results["7_position_bias"] = analysis_7_position(gpt4, items, categories)
    print("sensitivity"); results["sensitivity"] = sensitivity(items, all_items, args)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # example.csv: the binary items in the format judge_report.py expects.
    b = binary_items(items)
    pd.DataFrame({
        "id": [f"q{q}-t{t}-{a}-vs-{bb}" for q, t, a, bb in zip(b["question_id"], b["turn"], b["A"], b["B"])],
        "human": b["majority"], "judge": b["gpt4"], "category": b["category"], "turn": b["turn"],
    }).to_csv(args.out / "example.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    charts = args.out / "charts"
    a2b = results["2_gpt4_vs_human"]["binary"]["vs_majority"]
    chart_confusion(plt, a2b["confusion"]["matrix"], ["A better", "B better"], "GPT-4 verdict",
                    "Expert majority vote", charts, "confusion_binary")
    a4b = results["4_accuracy_trap"]["stronger_model_framing"]["binary"]
    chart_confusion(plt, a4b["confusion"]["matrix"], ["stronger model\nbetter", "weaker model\nbetter"],
                    "GPT-4 verdict", "Expert majority vote", charts, "confusion_binary_stronger_weaker")
    chart_ci_width(plt, results["5_labels_needed"], charts)
    a2 = results["2_gpt4_vs_human"]
    chart_by_category(plt, results["6_by_group"],
                      {k: a2[k]["vs_majority"]["kappa"]["value"] for k in ("binary", "three_class")}, charts)
    if args.blog_charts:
        blog_charts(plt, results, charts / "blog")

    print(f"wrote {args.out / 'results.json'}, example.csv and charts/")


if __name__ == "__main__":
    main()
