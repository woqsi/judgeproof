# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""judgeproof input: does your LLM judge see what the evaluation needs?

A small check for agent-eval pipelines, built on the four
input-assurance obligations in Xia et al., "Does the Judge See What the
Evaluation Requires? Input Assurance for LLM Agent Evaluation" (arXiv 2611.02676):

  1. Required content survives rendering.      -> `check` reads the tool calls
     and results out of the judge's input (parsing JSON, call syntax and
     labelled blocks; searching text only as a fallback) and compares them
     with the agent run, event by event: every tool name, argument, tool
     result, user message and final reply. It flags agent steps that reach the
     judge blank and steps shown out of order.
  2. Checkers cover their requirements.          -> `check --spec` fails if a
     judging criterion needs a part of the run that no enabled check covers.
  3. A failed check blocks later use.            -> `check` exits non-zero on any
     failure, so a CI step can stop before the judge runs (or its score is used).
  4. The judge reads the same bytes last checked. -> `check --manifest` records a
     SHA-256 of every checked packet; `verify` compares the bytes the judge
     actually received against it.

Inputs
  --run      the agent run: OpenAI Chat Completions messages (a JSON list, or an
             object with "messages"; assistant "tool_calls", "tool" messages) or
             Anthropic Messages ("messages" with tool_use / tool_result blocks,
             optional "system"). The format is detected.
  --packet   what the judge received. Either a captured OpenAI-compatible request
             body (.json, e.g. from `judgeproof capture` in a dry run), or the
             rendered prompt as plain text (.txt). Pass several if your judge makes
             several calls; content found in any of them counts.

Examples
  judgeproof input check --run run.json --packet judge_request.json
  judgeproof input check --run run.json --packet p1.json --packet p2.json \
      --spec spec.json --manifest checked.json
  judgeproof input verify --manifest checked.json --packet sent.json

Each line gets a confidence level: VERIFIED (a parser extracted it and it
matches exactly), FOUND_IN_TEXT (only the text-search fallback found it),
CHANGED (there, but different), CUT (a result shown only in part) or MISSING.
Settings (which levels pass, number tolerance, fields to ignore, ...) come
from --preset, a settings file (--config, ./judgeproof.toml or
[tool.judgeproof] in ./pyproject.toml) and flags; see docs/settings.md.
--json writes a machine-readable report.

Spec file (optional, for obligation 2), JSON:
  {"criteria": [{"id": "credit-promise-matches-policy", "needs": ["results", "reply"]}],
   "checks": ["names", "args", "results", "reply", "user"]}

Exit codes: 0 all checks passed, 1 a check failed, 2 bad input.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

from . import __version__
from .canary import MARKER, run_hash, suggested_out
from .events import LEVELS, PARTS
from .extract import read_packet
from .match import check
from .readers import UnreadRunError, read_run
from .settings import SettingsError, resolve
from .template import add_blank_steps, apply_canary
from .textsearch import normalise  # noqa: F401  (kept for code that imported it from here)

SCHEMA_VERSION = "1"


def _settings(args):
    cli = {}
    if getattr(args, "require", None):
        parts = [p.strip() for p in args.require.split(",") if p.strip()]
        unknown = sorted(set(parts) - set(PARTS))
        if unknown:
            raise SettingsError(f"unknown parts in --require: {unknown} (choose from {', '.join(PARTS)})")
        cli["require"] = parts
    if getattr(args, "min_result_coverage", None) is not None:
        cli["min_result_coverage"] = args.min_result_coverage
    if getattr(args, "run_format", None) is not None:
        cli["run_format"] = args.run_format
    return resolve(getattr(args, "config", None), getattr(args, "preset", None), cli)


# The reason codes that are best guesses, said in words in the terminal.
HINTS = {
    "reply_only": "its values appear only in the agent's final reply",
    "prose_only": "the tool is only named in prose, not shown as a call",
    "tool_list_only": "the tool is only in a list of available tools",
}
FORMATS = ("supported run formats: OpenAI Chat Completions, Anthropic Messages; "
           "OpenAI Responses and Gemini runs aren't read yet")


def _line(item) -> str:
    text = item.level
    if item.level in ("CUT", "CHANGED") and item.coverage is not None and item.part == "results":
        text += f" {item.coverage:.0%}"
    if item.reason:
        text += f" ({item.reason})"
        if item.reason in HINTS:
            text += f" [hint: {HINTS[item.reason]}]"
    if item.found_in and item.found_in.get("extractor"):
        text += f" [{item.found_in['extractor']}]"
    if item.detail:
        text += f": {item.detail}"
    return f"  [{'PASS' if item.passed else 'FAIL'}] {item.label}: {text}"


def _read_inputs(args, settings):
    """(run, [(path, bytes)]) or an error message that names the flag and file."""
    run_path = pathlib.Path(args.run)
    try:
        text = run_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"--run {run_path}: file not found"
    except (OSError, UnicodeDecodeError) as exc:
        return f"--run {run_path}: can't read it ({exc})"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return f"--run {run_path}: not valid JSON (line {exc.lineno}, column {exc.colno}); {FORMATS}"
    try:
        run = read_run(data, f"--run {run_path}", settings.run_format)
    except UnreadRunError as exc:   # its message already says what this version reads
        return str(exc)
    except ValueError as exc:
        return f"{exc}; {FORMATS}"
    raw_packets = []
    for p in args.packet:
        path = pathlib.Path(p)
        try:
            raw_packets.append((path, path.read_bytes()))
        except FileNotFoundError:
            return f"--packet {path}: file not found"
        except OSError as exc:
            return f"--packet {path}: can't read it ({exc})"
    return run, raw_packets


def _canary(args, settings, run, packets, items):
    """The canary check (experimental), when --canary-run / --canary-packet are given.
    Returns the summary's `template` field (None without them) or an error message."""
    c_run, c_packets = getattr(args, "canary_run", None), getattr(args, "canary_packet", None) or []
    if not c_run and not c_packets:
        return None
    if not c_run or not c_packets:
        return "--canary-run and --canary-packet go together (one --canary-run, one or more --canary-packet)"
    path = pathlib.Path(c_run)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"--canary-run {path}: file not found"
    except (OSError, ValueError) as exc:
        return f"--canary-run {path}: can't read it as JSON ({exc})"
    marker = data.get(MARKER) if isinstance(data, dict) else None
    real = json.loads(pathlib.Path(args.run).read_text(encoding="utf-8"))
    if not isinstance(marker, dict):
        return (f"--canary-run {path}: not a canary run; make one with "
                f'"judgeproof input canary --run {args.run} --out {suggested_out(args.run)}"')
    if marker.get("source_sha256") != run_hash(real):
        return (f'{args.run} changed since {path} was made; run '
                f'"judgeproof input canary --run {args.run} --out {path} --force" again (it is a canary of the old '
                f'run, so --force is needed to replace it)')
    try:
        canary_run = read_run(data, f"--canary-run {path}", settings.run_format)
    except ValueError as exc:
        return str(exc)
    canary_packets = []
    for p in c_packets:
        pp = pathlib.Path(p)
        try:
            canary_packets.append(read_packet(pp, pp.read_bytes(), settings.extractors))
        except FileNotFoundError:
            return f"--canary-packet {pp}: file not found"
        except OSError as exc:
            return f"--canary-packet {pp}: can't read it ({exc})"
    canary_items, _ = check(canary_run, canary_packets, settings, all_copies="other")
    cross_items, _ = check(run, canary_packets, settings, all_copies="other")
    real_text = "\n".join(p.full_text for p in packets)
    stats = apply_canary(run, canary_run, items, canary_items, cross_items, real_text)
    add_blank_steps(run, items, set(settings.require))
    return {"packets": len(canary_packets), **stats}


def _item_dict(item, canary_checked: bool) -> dict:
    d = item.as_dict()
    if canary_checked:
        d["template_found_in"] = item.template_found_in
    return d


def cmd_check(args) -> int:
    try:
        settings = _settings(args)
    except SettingsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    error = _read_inputs(args, settings)
    if isinstance(error, str):
        print(f"error: {error}", file=sys.stderr)
        return 2
    run, raw_packets = error
    for warning in run.warnings:
        print(f"warning: --run {args.run}: {warning}", file=sys.stderr)
    for path, raw in raw_packets:
        if path.suffix.lower() == ".json":
            try:
                json.loads(raw)
            except (json.JSONDecodeError, ValueError, UnicodeDecodeError):
                print(f"warning: --packet {path} is not valid JSON; reading it as plain text", file=sys.stderr)
    packets = [read_packet(path, raw, settings.extractors) for path, raw in raw_packets]
    canary_on = bool(getattr(args, "canary_run", None) or getattr(args, "canary_packet", None))
    items, skipped = check(run, packets, settings, all_copies="real" if canary_on else None)
    template = _canary(args, settings, run, packets, items)
    if isinstance(template, str):
        print(f"error: {template}", file=sys.stderr)
        return 2

    failures: list[str] = []
    print(f"Settings: preset {settings.preset} ({settings.source}); passing levels: {', '.join(settings.pass_levels)}")
    print(f"Obligation 1: required content survives rendering ({len(packets)} judge packet(s), {run.format} run)")
    for item in items:
        if not item.required:
            continue
        print(_line(item))
        if not item.passed:
            failures.append(item.label)
    hidden = [p for p in PARTS if p not in settings.require and any(i.part == p for i in items)]
    if hidden:
        print(f"  not required: {', '.join(hidden)} (in the JSON report with required: false)")
    if skipped:
        print(f"  not checked: {len(skipped)} short value(s) (shorter than {settings.text_min_value_length} "
              "characters, in calls found only by text search):")
        for entry in skipped:
            print(f"    - {entry['label']}: {json.dumps(entry['value'], ensure_ascii=False)}")

    if args.spec:
        print("Obligation 2: checks cover what each judging criterion needs")
        try:
            spec = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: spec: {exc}", file=sys.stderr)
            return 2
        enabled = set(settings.require)
        spec_checks = set(spec.get("checks", sorted(enabled)))
        for criterion in spec.get("criteria", []):
            needs = set(criterion.get("needs", []))
            uncovered = sorted(needs - (spec_checks & enabled))
            ok = not uncovered
            print(f"  [{'PASS' if ok else 'FAIL'}] criterion {criterion.get('id')!r} needs {sorted(needs)}"
                  + ("" if ok else f"; no enabled check covers {uncovered}"))
            if not ok:
                failures.append(f"criterion {criterion.get('id')} uncovered")

    if args.manifest:
        manifest = {
            "tool": "judgeproof input check",
            "passed": not failures,
            "run_sha256": hashlib.sha256(pathlib.Path(args.run).read_bytes()).hexdigest(),
            "packets": [{"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                        for path, raw in raw_packets],
        }
        pathlib.Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Obligation 4: wrote SHA-256 of {len(raw_packets)} checked packet(s) to {args.manifest}")

    if getattr(args, "json", None):
        by_level = {level: sum(1 for i in items if i.level == level) for level in LEVELS}
        passed_items = sum(1 for i in items if i.passed)
        not_required = sum(1 for i in items if not i.required)
        report = {
            "schema_version": SCHEMA_VERSION,
            "tool": "judgeproof input check",
            "judgeproof_version": __version__,
            "run": {"path": str(args.run), "format": run.format,
                    "template": str(args.canary_run) if template is not None else None},
            "passed": not failures,
            "summary": {"total": len(items), "passed": passed_items, "failed": len(items) - passed_items,
                        "skipped": len(skipped), "not_required": not_required, "by_level": by_level,
                        "template": template},
            "settings": settings.as_dict(),
            "items": [_item_dict(item, template is not None) for item in items],
            "skipped": skipped,
        }
        if run.warnings:
            report["warnings"] = [f"--run {args.run}: {w}" for w in run.warnings]
        try:
            pathlib.Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write report: {exc}", file=sys.stderr)
            return 2

    required = [i for i in items if i.required]
    text_only = sum(1 for i in required if i.passed and i.level == "FOUND_IN_TEXT")
    print("Obligation 3: a failed check blocks later use")
    if failures:
        print(f"  BLOCK: {len(failures)} check(s) failed; exit 1 so the pipeline stops before using the judge")
        if text_only:
            print(f"  ({text_only} of the passing checks found by text search only; "
                  "--preset strict counts parsed matches only)")
        return 1
    notes = []
    if text_only:
        notes.append(f"{text_only} of {len(required)} found by text search only; --preset strict counts parsed "
                     "matches only")
    if template is None and run.calls and any(i.part == "names" and i.required for i in items):
        notes.append("canary check not run: example calls in your judge prompt can't be told from real ones")
    elif template is not None:
        notes.append(f"canary check: {template['template_only']} found only in your eval's own text, "
                     f"{template['undecidable']} undecidable")
    note = f" ({'; '.join(notes)})" if notes else ""
    print(f"  OK: all checks passed{note}")
    return 0


def cmd_verify(args) -> int:
    try:
        manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
        sent = [(p, pathlib.Path(p).read_bytes()) for p in args.packet]
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("Obligation 4: the judge reads the same bytes last checked")
    if not manifest.get("passed"):
        print("  [FAIL] the manifest records a failed check; these packets must not be used")
        return 1
    checked = {p["sha256"] for p in manifest.get("packets", [])}
    bad = 0
    for path, raw in sent:
        digest = hashlib.sha256(raw).hexdigest()
        ok = digest in checked
        bad += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {path}: sha256 {digest[:16]}... "
              + ("matches a checked packet" if ok else "was never checked (changed after checking?)"))
    return 1 if bad else 0
