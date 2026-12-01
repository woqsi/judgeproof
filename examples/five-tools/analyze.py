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
"""Read the fake judge's captures and report which parts of the run each judge saw.

For every captured request it searches the decoded prompt for the run's tracer
strings (run/canaries.json) and measures how much of the 9,892-character
help-center article survived. Writes results.json and results_table.md.

Usage:  python -I analyze.py [captures_dir]
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
CANARIES = json.loads((HERE / "run" / "canaries.json").read_text())
RUN = json.loads((HERE / "run" / "support_run.json").read_text())
ARTICLE = RUN["parts"]["calls"][1]["result"]

# label -> (tool, route shown in the table); filled in as tools are added
ROUTES = json.loads((HERE / "routes.json").read_text())


def collect_text(node, out):
    """Every string in the request body, decoded from JSON, in document order."""
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key in ("model", "temperature", "seed", "stream", "n", "top_p"):
                continue
            collect_text(value, out)
    elif isinstance(node, list):
        for value in node:
            collect_text(value, out)


def normalise(text: str) -> str:
    # undo one more level of JSON escaping (a tool may embed json.dumps output
    # inside its prompt), then collapse whitespace
    text = text.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t").replace("\\\\", "\\")
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    return re.sub(r"\s+", " ", text)


ARTICLE_LINES = [normalise(line).strip() for line in ARTICLE.splitlines() if line.strip()]


def article_kept(prompt_norm: str) -> int:
    """Characters of the article whose lines appear verbatim in the prompt."""
    return sum(len(line) for line in ARTICLE_LINES if line in prompt_norm)


def analyse_request(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    body = json.loads(raw or b"{}")
    pieces = []
    for key in ("messages", "input", "instructions", "prompt", "system"):
        if key in body:
            collect_text(body[key], pieces)
    text = normalise("\n".join(pieces))
    found = {name: (normalise(value) in text) for name, value in CANARIES.items()}
    return {
        "file": str(path.relative_to(path.parent.parent.parent)) if len(path.parts) > 2 else path.name,
        "bytes": len(raw),
        "prompt_chars": len(text),
        "found": found,
        "article_chars_kept": article_kept(text),
    }


def main() -> None:
    captures = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "captures"
    article_total = sum(len(line) for line in ARTICLE_LINES)
    results = {"article_chars_total": article_total, "routes": []}
    for label in sorted(p.name for p in captures.iterdir() if p.is_dir()):
        requests = sorted((captures / label).glob("*.request.json"))
        if not requests:
            continue
        per_request = [analyse_request(r) for r in requests]
        union = {name: any(r["found"][name] for r in per_request) for name in CANARIES}
        tool, route, builder = ROUTES.get(label, ["?", label, "?"])[:3]
        results["routes"].append({
            "label": label, "tool": tool, "route": route, "text_built_by": builder,
            "judge_calls": len(per_request),
            "seen_in_any_call": union,
            "article_chars_kept_max": max(r["article_chars_kept"] for r in per_request),
            "requests": per_request,
        })
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    def mark(ok):
        return "yes" if ok else "**no**"

    rows = [
        "| Tool | Route | Who turns the run into text | Judge calls | Tool names | Arguments | Tool results | Long result kept | User message | Final reply |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results["routes"]:
        s = r["seen_in_any_call"]
        names = s["tool_name_1"] and s["tool_name_2"]
        args = s["tool_args_1"] and s["tool_args_2"]
        res = s["tool_result_1"] and (s["tool_result_2_start"] or s["tool_result_2_end"])
        kept = r["article_chars_kept_max"]
        kept_txt = "all" if kept == article_total else ("none" if kept == 0 else f"{kept:,} of {article_total:,} chars")
        rows.append(
            f"| {r['tool']} | {r['route']} | {r['text_built_by']} | {r['judge_calls']} | {mark(names)} | {mark(args)} | {mark(res)} | "
            f"{kept_txt} | {mark(s['user_message'])} | {mark(s['final_reply'])} |"
        )
    (HERE / "results_table.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    print()
    for r in results["routes"]:
        for q in r["requests"]:
            missing = [k for k, v in q["found"].items() if not v]
            print(f"{r['label']:<28} {q['file']:<60} kept={q['article_chars_kept']:>5}  missing={missing}")


if __name__ == "__main__":
    main()
