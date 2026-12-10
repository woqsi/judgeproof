# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Clean corpus (plan 4.1): every keyed judge request, item by item.

Each case is a folder with an expected.json written by hand: what the judge
really saw of each part of the run, at which confidence level, and the reason
code where it is certain. The test runs `judgeproof input check ... --json`
and compares the report with the key (contract v2).
"""
import pytest

from ..qa.cli import check, need_report
from ..qa.keys import CHECK_PARTS, KEY_LEVELS, Settings, all_cases, compare, summary_problems
from ..qa.runs import read_run

CASES = all_cases()
IDS = [c.id for c in CASES]


def _flags(require=None, preset=None):
    out = []
    if require:
        out += ["--require", require]
    if preset:
        out += ["--preset", preset]
    return out


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_answer_key_matches_its_run(case):
    """The key itself: one names item per call, one args item per argument, one
    results item per result, user and reply once, blank steps only where the run
    has a step with only calls. (Checks the test data, not judgeproof.)"""
    run = read_run(case.run)
    got = [(e.part, e.tool, e.key) for e in case.expected if e.part not in ("blank_step", "order")]
    want = [("user", None, None)]
    for c in run.calls:
        want.append(("names", c.name, None))
        want += [("args", c.name, k) for k in c.args]
        want.append(("results", c.name, None))
    want.append(("reply", None, None))
    assert sorted(got, key=str) == sorted(want, key=str)
    assert all(e.level in KEY_LEVELS and set(e.accept) <= set(KEY_LEVELS) for e in case.expected)
    blank = [e for e in case.expected if e.part == "blank_step"]
    assert all(e.step in run.call_only_steps for e in blank)
    assert case.passed_default == case.expected_passed(Settings())
    for p in case.packets:
        assert p.exists(), p


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_report_matches_answer_key(case, tmp_path):
    o = check(case.run, case.packets, workdir=tmp_path)
    report = need_report(o)
    problems = compare(case.expected, report) + summary_problems(report, case.skipped)
    assert not problems, f"{case.id}: report differs from the answer key:\n  " + "\n  ".join(problems) + "\n" + o.explain()
    assert report.get("passed") is case.passed_default, f"{case.id}: top-level passed"
    assert o.code == (0 if case.passed_default else 1), o.explain()


@pytest.mark.parametrize("preset", ["strict", "lenient"])
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_verdict_under_presets(case, preset, tmp_path):
    s = {"strict": Settings(pass_levels=("VERIFIED",)),
         "lenient": Settings(pass_levels=("VERIFIED", "FOUND_IN_TEXT", "CUT"), min_result_coverage=0.5)}[preset]
    want = case.expected_passed(s)
    o = check(case.run, case.packets, *_flags(preset=preset), workdir=tmp_path)
    report = need_report(o)
    assert report.get("passed") is want and o.code == (0 if want else 1), (
        f"{case.id} with --preset {preset}: expected passed={want}\n" + o.explain())


ROUTED = [c for c in CASES if c.route_require]


@pytest.mark.parametrize("case", ROUTED, ids=[c.id for c in ROUTED])
def test_route_held_to_what_its_criterion_needs(case, tmp_path):
    """routes.json says which parts each eval route needs; with --require set to
    those, the verdict follows the key for just those parts."""
    req = tuple(case.route_require.split(","))
    assert set(req) <= set(CHECK_PARTS)
    s = Settings(require=req)
    want = case.expected_passed(s)
    o = check(case.run, case.packets, *_flags(require=case.route_require), workdir=tmp_path)
    report = need_report(o)
    problems = compare(case.expected, report, s)  # parts not required are left out of items (v2 6d)
    assert not problems, f"{case.id} with --require {case.route_require}:\n  " + "\n  ".join(problems)
    assert report.get("passed") is want and o.code == (0 if want else 1), (
        f"{case.id} with --require {case.route_require}: expected passed={want}\n" + o.explain())
