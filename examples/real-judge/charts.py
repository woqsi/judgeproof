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
"""Draw the post's two figures from results.json (no API calls).

  judge-setups.png   correct vs wrong replies passed, for each judge setup
  what-the-judge-sees.png   which parts of the run reach the judge, by tool route
                            (from ../five-tools/results.json's table, typed in below)

Usage:  python -I charts.py OUT_DIR
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())["overall"]

BG, FG, MUTED, FAINT, LINE = "#111412", "#ecefea", "#9aa19c", "#7f8681", "#232825"
GOOD, BAD = "#4a90d9", "#d9773a"  # validated: dark surface, CVD-safe pair
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "DejaVu Sans"],
                     "text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": FG})


def setups_chart(out):
    rows = [
        ("Question + reply only", "default"),
        ("Question + reply only, reasoning on", "default_reasoning"),
        ("With tool calls", "history"),
        ("With tool calls, reasoning on", "history_reasoning"),
        ("Bigger judge (gpt-5.4), with tool calls", "history_big"),
    ]
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    h = 0.32
    for i, (label, key) in enumerate(rows):
        y = len(rows) - 1 - i
        good = R["correct_replies"][key]
        bad = R["wrong_replies"][key]
        for off, s, color in ((h / 2 + 0.02, good, GOOD), (-h / 2 - 0.02, bad, BAD)):
            v = s["pass_rate"] * 100
            ax.barh(y + off, max(v, 0.4), height=h, color=color, edgecolor=BG, linewidth=2)
            ax.text(v + 1.2, y + off, f"{v:.0f}%  ({s['passed']}/{s['gradings']})", va="center",
                    ha="left", fontsize=17, color=FG if color == BAD else MUTED)
        ax.text(-1.5, y, label, va="center", ha="right", fontsize=19, color=FG)
    ax.set_xlim(0, 118)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=16)
    for x in (25, 50, 75, 100):
        ax.axvline(x, color=LINE, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(axis="x", length=0, pad=8)
    fig.text(0.02, 0.95, "What a real LLM judge passed, by setup", fontsize=28, weight="bold", color=FG)
    fig.text(0.02, 0.905, "gpt-5.4-mini unless noted · 40 support-bot runs (16 correct, 24 wrong) · "
             "3 gradings per run (1 for gpt-5.4)", fontsize=16, color=MUTED)
    for x0, color, text in ((0.02, GOOD, "Correct replies passed (higher is better)"),
                            (0.36, BAD, "Wrong replies passed (lower is better)")):
        fig.patches.append(FancyBboxPatch((x0, 0.845), 0.014, 0.025, boxstyle="round,pad=0,rounding_size=0.004",
                                          transform=fig.transFigure, color=color))
        fig.text(x0 + 0.02, 0.857, text, fontsize=17, va="center", color=FG)
    fig.text(0.02, 0.025, "woq.si · Inspect model_graded_qa · tested 1 Dec 2026", fontsize=14, color=FAINT)
    plt.subplots_adjust(left=0.30, right=0.97, top=0.80, bottom=0.10)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def sees_chart(out):
    # From ../five-tools/results_table.md (Test 1, fake judge): what reached the judge.
    parts = ["User message", "Tool names", "Tool arguments", "Tool results (incl. policy)", "Final reply"]
    routes = [
        ("DeepEval\ntask completion", [1, 1, 1, 1, 1]),
        ("Inspect\ndefault", [1, 0, 0, 0, 1]),
        ("Inspect\nwith history", [1, 1, 1, 1, 1]),
        ("promptfoo\ngoal-success", [0, 1, 0, 0, 1]),
        ("promptfoo\nllm-rubric", [0, 0, 0, 0, 1]),
    ]
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(-0.5, len(routes) - 0.5)
    ax.set_ylim(-0.6, len(parts) - 0.4)
    ax.axis("off")
    for j, (name, row) in enumerate(routes):
        ax.text(j, len(parts) - 0.15, name, ha="center", va="bottom", fontsize=19, color=FG, linespacing=1.3)
        for i, sent in enumerate(row):
            y = len(parts) - 1 - i
            ax.add_patch(FancyBboxPatch((j - 0.42, y - 0.36), 0.84, 0.72, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor="#16191a" if sent else "#2a1a14",
                                        edgecolor=GOOD if sent else BAD, linewidth=2))
            ax.text(j, y, "sent" if sent else "not sent", ha="center", va="center", fontsize=18,
                    color=FG if sent else BAD, weight="bold" if not sent else "normal")
    for i, p in enumerate(parts):
        fig.text(0.215, 0.08 + (len(parts) - 1 - i) * 0.1264 + 0.08, p, ha="right", va="center",
                 fontsize=18, color=FG)
    fig.text(0.02, 0.95, "What the LLM judge actually receives", fontsize=28, weight="bold", color=FG)
    fig.text(0.02, 0.905, "One support-agent run through each tool's agent-judging route, "
             "recorded with a local stub judge. \"With history\" is Inspect's include_history=True", fontsize=16, color=MUTED)
    fig.text(0.02, 0.025, "woq.si · Opik and Phoenix pass on what you give them, so they're not shown · "
             "tested 13 Nov 2026", fontsize=14, color=FAINT)
    plt.subplots_adjust(left=0.23, right=0.99, top=0.74, bottom=0.08)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    setups_chart(out / "judge-setups.png")
    sees_chart(out / "what-the-judge-sees.png")
    print("wrote", out / "judge-setups.png", out / "what-the-judge-sees.png")
