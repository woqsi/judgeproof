# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Run a #97 row or an R5 pair, and reduce the outcome to its verdict.

A verdict is the exit code plus, when a report was written, `passed`, `summary` and every item's
(part, step, tool, key, required, level, reason, coverage, passed). Wording (`detail`) and paths are left out:
R4/R5 ask for zero verdict changes, not zero wording changes.

The snapshot `today.json` holds the verdicts of the line's base commit (release/0.2 @ 9406c41 for the 0.2 line).
Regenerate it on each line's base before that line's QA round: `python -m tests.qa97 snapshot`.
"""
from __future__ import annotations

import json
import pathlib
import tempfile

from ..qa.cli import Outcome, check, judgeproof
from .rows import PACKETS, Row, snapshot_rows

ROOT = pathlib.Path(__file__).resolve().parents[2]
SNAPSHOT = pathlib.Path(__file__).with_name("today.json")
ITEM_KEYS = ("part", "step", "tool", "key", "required", "level", "reason", "coverage", "passed")


def write_row(row: Row, workdir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    workdir.mkdir(parents=True, exist_ok=True)
    safe = row.id.replace("/", "__").replace("@", "_at_")
    run = workdir / f"{safe}.run.json"
    run.write_text(json.dumps(row.run, indent=1, ensure_ascii=False), encoding="utf-8")
    packet = workdir / f"packet-{row.packet}.txt"
    packet.write_text(PACKETS[row.packet], encoding="utf-8")
    return run, packet


def run_row(row: Row, workdir: pathlib.Path) -> tuple[Outcome, pathlib.Path]:
    run, packet = write_row(row, workdir)
    flags = ["--run-format", row.force] if row.force else []
    return check(run, [packet], *flags, workdir=workdir), run


def verdict(o: Outcome) -> dict:
    v: dict = {"exit": o.code, "crash": bool(o.crash)}
    r = o.report
    if isinstance(r, dict):
        v["passed"] = r.get("passed")
        v["summary"] = r.get("summary")
        v["items"] = [[it.get(k) for k in ITEM_KEYS] for it in r.get("items", [])]
        v["skipped"] = [[s.get(k) for k in ITEM_KEYS if k in s] for s in r.get("skipped", [])]
    return v


# ------------------------------------------------------------------------------------------- R5 pairs

def r5_pairs() -> list[tuple[str, list]]:
    """(id, argv) for every corpus case (default and strict), every five-tools capture against the
    example run, and the agreement reports on the MT-Bench files. argv lacks --json (added by the runner)."""
    pairs = []
    for key in sorted((ROOT / "tests" / "corpus").rglob("expected.json")):
        k = json.loads(key.read_text(encoding="utf-8"))
        run = (key.parent / k["run"]).resolve()
        packets = [(key.parent / p).resolve() for p in k["packets"]]
        name = key.parent.relative_to(ROOT / "tests" / "corpus").as_posix()
        base = ["input", "check", "--run", run] + [x for p in packets for x in ("--packet", p)]
        pairs.append((f"R5/corpus/{name}/default", base))
        pairs.append((f"R5/corpus/{name}/strict", base + ["--preset", "strict"]))
        if k.get("route_require"):
            pairs.append((f"R5/corpus/{name}/route_require", base + ["--require", k["route_require"]]))
    ft = ROOT / "examples" / "five-tools"
    run = ft / "run" / "support_run.json"
    for req in sorted((ft / "captures").glob("*/*.request.json")):
        pairs.append((f"R5/five-tools/{req.parent.name}/{req.stem}",
                      ["input", "check", "--run", run, "--packet", req]))
    for csv in [ROOT / "tests" / "fixtures" / "mtbench_binary.csv",
                ROOT / "tests" / "fixtures" / "mtbench_stronger_weaker.csv",
                ROOT / "examples" / "mt-bench" / "example.csv",
                ROOT / "examples" / "mt-bench" / "example_stronger_weaker.csv"]:
        pairs.append((f"R5/mt-bench/{csv.parent.name}/{csv.name}", ["agreement", csv]))
    return pairs


def run_pair(argv: list, workdir: pathlib.Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / "pair.json"
    if out.exists():
        out.unlink()
    o = judgeproof(*argv, "--json", out)
    if argv[0] == "agreement":
        v = {"exit": o.code, "crash": bool(o.crash)}
        if out.exists():
            rep = json.loads(out.read_text(encoding="utf-8"))
            rep.pop("judgeproof_version", None)
            v["report"] = rep
        return v
    if out.exists():
        o.report = json.loads(out.read_text(encoding="utf-8"))
    return verdict(o)


# ------------------------------------------------------------------------------------------- snapshot

def take_snapshot() -> dict:
    import judgeproof
    data = {"judgeproof_version": judgeproof.__version__, "rows": {}, "pairs": {}}
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for row in snapshot_rows():
            o, _ = run_row(row, d / "rows")
            data["rows"][row.id] = verdict(o)
        for pid, argv in r5_pairs():
            data["pairs"][pid] = run_pair(argv, d / "pairs")
    return data


def load_snapshot() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))
