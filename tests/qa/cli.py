# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Run `judgeproof` in-process and read its JSON report.

A crash inside judgeproof is caught and kept as text, so a test reports
"judgeproof raised ..." instead of failing inside this helper.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import pathlib
import traceback
from dataclasses import dataclass, field

_counter = itertools.count()


@dataclass
class Outcome:
    argv: list
    code: int | None
    stdout: str = ""
    stderr: str = ""
    crash: str | None = None
    report: dict | None = None
    report_error: str | None = None
    extra: dict = field(default_factory=dict)

    def short(self) -> str:
        """One line saying what happened, for tables."""
        if self.crash:
            return "CRASH " + self.crash.strip().splitlines()[-1][:80]
        if self.report is None:
            tail = (self.stderr.strip().splitlines() or [""])[-1][:80]
            return f"exit {self.code}, no report ({tail})"
        return f"exit {self.code}, passed={self.report.get('passed')}"

    def explain(self) -> str:
        """Several lines for assertion messages."""
        lines = [f"judgeproof {' '.join(str(a) for a in self.argv)}", f"exit code: {self.code}"]
        if self.crash:
            lines.append("judgeproof raised:\n" + self.crash)
        if self.report is None:
            lines.append(f"no JSON report ({self.report_error or 'file not written'})")
        if self.stderr.strip():
            lines.append("stderr (last 15 lines):\n" + "\n".join(self.stderr.strip().splitlines()[-15:]))
        return "\n".join(lines)


def judgeproof(*argv, cwd: str | os.PathLike | None = None) -> Outcome:
    """Call `judgeproof.cli.main(argv)`; return exit code, output and any crash."""
    from judgeproof.cli import main

    args = [str(a) for a in argv]
    out, err = io.StringIO(), io.StringIO()
    code, crash = None, None
    old = os.getcwd()
    try:
        if cwd is not None:
            os.chdir(cwd)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(args)
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 2)
    except Exception:  # judgeproof crashed: keep the traceback for the report
        crash = traceback.format_exc()
    finally:
        os.chdir(old)
    if code is None and crash is None:
        code = 0
    return Outcome(argv=args, code=code, stdout=out.getvalue(), stderr=err.getvalue(), crash=crash)


def check(run, packets, *flags, workdir: pathlib.Path, cwd=None) -> Outcome:
    """`judgeproof input check --run RUN --packet P... FLAGS --json OUT`, with the report loaded."""
    workdir = pathlib.Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    report_path = workdir / f"report-{next(_counter)}.json"
    argv = ["input", "check", "--run", pathlib.Path(run).resolve()]
    for p in packets:
        argv += ["--packet", pathlib.Path(p).resolve()]
    argv += [str(f) for f in flags]
    argv += ["--json", report_path]
    o = judgeproof(*argv, cwd=cwd)
    if report_path.exists():
        try:
            o.report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError as e:
            o.report_error = f"report is not valid JSON: {e}"
    return o


def need_report(o: Outcome) -> dict:
    """The report, or a clear test failure saying why there is none."""
    import pytest

    if o.report is None or not isinstance(o.report, dict):
        pytest.fail("judgeproof wrote no usable JSON report.\n" + o.explain(), pytrace=False)
    return o.report
