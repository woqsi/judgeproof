# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The labels-needed Monte Carlo band (tests/qa/mc.py, woqsi/ops#98) is neither vacuous nor too tight.

The full measurement (800 runs on other seeds, and deliberate mistakes) is on woqsi/ops#98. This is the quick
version the suite keeps: the spread file covers every golden command, two other seeds per command pass, and a
report whose CI widths moved by 10% fails.
"""
from __future__ import annotations

import copy
import json
import math
import pathlib

import numpy as np
import pytest

from .qa import mc
from .qa.cli import judgeproof

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests/corpus/agreement/golden_0.2.0.json").read_text(encoding="utf-8"))["commands"]
LN = {n: c for n, c in GOLDEN.items() if c["argv"][0] == "labels-needed"}


def _with_seed(argv, seed):
    argv = list(argv)
    if "--seed" in argv:
        i = argv.index("--seed")
        del argv[i:i + 2]
    return argv + ["--seed", str(seed)]


def test_spread_file_covers_every_golden_command():
    assert mc.EXACT_NUMPY, "exact_on_numpy must name the numpy the goldens were verified on"
    for name, c in LN.items():
        spread = mc.SPREAD["commands"].get(mc.key(c["argv"]))
        assert spread, f"{name}: no spread for {mc.key(c['argv'])!r}; run python -m tests.corpus.agreement.spread"
        assert set(spread) == set(mc.simulated_fields(c["json"])), f"{name}: spread fields don't match the golden"


@pytest.mark.parametrize("seed", [4242, 4243])
@pytest.mark.parametrize("name", sorted(LN))
def test_other_seeds_pass_the_band(tmp_path, monkeypatch, name, seed):
    """Another seed is what another numpy looks like: it must pass the tolerant comparison."""
    monkeypatch.setattr(mc, "EXACT_NUMPY", ())
    out = tmp_path / "out.json"
    r = judgeproof(*_with_seed(LN[name]["argv"], seed), "--json", out, cwd=ROOT)
    assert r.code == 0, r.explain()
    problems = mc.mc_problems(json.loads(out.read_text(encoding="utf-8")), LN[name]["json"], LN[name]["argv"])
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("name", sorted(LN))
def test_widths_ten_percent_off_fail(monkeypatch, name):
    monkeypatch.setattr(mc, "EXACT_NUMPY", ())
    bad = copy.deepcopy(LN[name]["json"])
    for g in bad["grid"]:
        g["median_width"] *= 1.10
        g["iqr"] = [x * 1.10 for x in g["iqr"]]
    # keep the derived numbers consistent, so only the band can catch it
    bad["c"] = float(np.median([g["median_width"] * math.sqrt(g["n"]) for g in bad["grid"] if g["n"] >= mc.FIT_MIN_N]))
    bad["labels_needed"] = math.ceil((bad["c"] / bad["target_width"]) ** 2)
    problems = mc.mc_problems(bad, LN[name]["json"], LN[name]["argv"])
    assert problems and not any("median of" in p or "ceil" in p for p in problems), problems


def test_exact_on_the_recording_numpy(monkeypatch):
    """On the goldens' own numpy and platform nothing may move at all."""
    name = sorted(LN)[0]
    monkeypatch.setattr(mc.np, "__version__", mc.EXACT_NUMPY[0])
    monkeypatch.setattr(mc, "platform_tag", lambda: mc.EXACT_PLATFORM)
    bad = copy.deepcopy(LN[name]["json"])
    bad["c"] = bad["c"] * (1 + 1e-12)
    assert mc.mc_problems(bad, LN[name]["json"], LN[name]["argv"])
