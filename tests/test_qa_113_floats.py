# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""QA's attack round on the 16-ULP float comparison and the labels-needed platform key (woqsi/ops#113).

1. `tests/qa/floats.py` lets only a float's last bits move: ints, strings, booleans, None, keys and list
   lengths stay exact, and NaN, infinities and zero keep `==`'s meaning.
2. Headroom, on any machine: the goldens that are compared within 16 ULP still match when z is moved by up to
   2 ULP either way. CPython builds differ by 1 ULP in `NormalDist().inv_cdf` (fused or unfused multiply-add
   in `_statistics`), so this test fails on QA's own Mac for anything that would fail on another build.
3. `labels-needed`'s exact mode is on where its goldens were recorded and off on every other platform key.
"""
from __future__ import annotations

import math
import platform
import sys
from statistics import NormalDist

import numpy as np
import pytest

import judgeproof.agreement as agreement

from . import test_attack_097 as t097
from . import test_contract_031_compat as c031
from .qa import mc
from .qa.floats import ULPS, close, same


def _step(x: float, k: int) -> float:
    """x moved by k units in the last place (k may be negative)."""
    for _ in range(abs(k)):
        x = math.nextafter(x, math.inf if k > 0 else -math.inf)
    return x


# ------------------------------------------------------------------------------------- 1. the comparison

WILSON_END = 0.82804517085469   # a real Wilson end from the R5 MT-Bench pair (staging CI, woqsi/ops#113)


@pytest.mark.parametrize("a,b,want", [
    (WILSON_END, _step(WILSON_END, ULPS), True),
    (WILSON_END, _step(WILSON_END, -ULPS), True),
    (WILSON_END, _step(WILSON_END, ULPS + 1), False),
    (WILSON_END, _step(WILSON_END, -ULPS - 1), False),
    (2.597962730397544, _step(2.597962730397544, ULPS + 1), False),
    (WILSON_END, -WILSON_END, False),
    (1e-300, -1e-300, False),
    (0.0, -0.0, True),                          # == says so; JSON readers keep -0.0, a report never needs both
    (math.nan, math.nan, False),                # a report never writes NaN (null instead); never "close"
    (math.inf, math.inf, True),
    (math.inf, -math.inf, False),
    (math.inf, sys.float_info.max, False),
    (0.0, 1.0842021724855044e-19, False),       # Wilson's lower end at 0 successes: 0.0 on one build, this on
                                                # the other; the bootstrap's 0.0 hides it in a report today
])
def test_floats_move_only_in_their_last_bits(a, b, want):
    assert close(a, b) is want
    assert close(b, a) is want


@pytest.mark.parametrize("a,b", [
    (169, 170), (169, 169.00000000000003), ("0.1", "0.10000000000000002"), ("a", "b"),
    (None, 0.0), (0.0, None), (True, False), ([0.5], [0.5, 0.5]), ({"a": 1.0}, {"a": 1.0, "b": 1.0}),
    ({"a": 1.0}, {"b": 1.0}), ({"a": [1.0]}, {"a": 1.0}), ([], {}),
])
def test_everything_else_stays_exact(a, b):
    assert not same(a, b)
    assert not same(b, a)


def test_nested_floats_use_the_tolerance_and_nothing_else():
    golden = {"per_label": {"B": {"recall_ci": [0.61, WILSON_END], "human_count": 41}}, "passed": True}
    moved = {"per_label": {"B": {"recall_ci": [0.61, _step(WILSON_END, 2)], "human_count": 41}}, "passed": True}
    assert same(moved, golden)
    moved["per_label"]["B"]["recall_ci"][1] = _step(WILSON_END, ULPS + 1)
    assert not same(moved, golden)
    moved["per_label"]["B"]["recall_ci"][1] = WILSON_END
    moved["per_label"]["B"]["human_count"] = 42
    assert not same(moved, golden)


def test_contains_keeps_old_fields_exact_except_last_bits():
    """test_attack_097._contains: the 0.2.0 report must sit inside the new one, field for field."""
    old = {"kappa": {"ci95": [0.5, WILSON_END]}, "labels": ["A", "B"]}
    assert t097._contains(old, {"kappa": {"ci95": [0.5, _step(WILSON_END, -1)], "extra": 1}, "labels": ["A", "B"],
                                "new": True})
    assert not t097._contains(old, {"kappa": {"ci95": [0.5, _step(WILSON_END, ULPS + 1)]}, "labels": ["A", "B"]})
    assert not t097._contains(old, {"kappa": {"ci95": [0.5, WILSON_END]}, "labels": ["A"]})
    assert not t097._contains(old, {"kappa": {"ci95": [0.5, WILSON_END, 0.9]}, "labels": ["A", "B"]})
    assert not t097._contains(old, {"labels": ["A", "B"]})


# ------------------------------------------------------------------------------------------ 2. headroom

NUDGES = (-2, -1, 1, 2)


def _nudged(k: int):
    class Nudged(NormalDist):
        def inv_cdf(self, p):
            return _step(super().inv_cdf(p), k)
    return Nudged


def _patch_z(monkeypatch, k: int) -> None:
    z0 = NormalDist().inv_cdf(0.975)
    monkeypatch.setattr(agreement, "NormalDist", _nudged(k))
    assert agreement.NormalDist().inv_cdf(0.975) == _step(z0, k)   # the patch reaches agreement's Wilson z


R5_AGREEMENT = [(pid, argv) for pid, argv in t097.PAIRS if argv[0] == "agreement" and pid in t097.SNAP["pairs"]]


@pytest.mark.parametrize("k", NUDGES)
@pytest.mark.parametrize("pid,argv", R5_AGREEMENT, ids=[p[0] for p in R5_AGREEMENT])
def test_r5_agreement_pairs_hold_with_z_moved(monkeypatch, tmp_path, pid, argv, k):
    _patch_z(monkeypatch, k)
    t097.test_behaviour_diff(pid, argv, tmp_path)


C031_AGREEMENT = sorted(n for n, g in c031.GOLDEN.items() if g["argv"][0] == "agreement")


@pytest.mark.parametrize("k", NUDGES)
@pytest.mark.parametrize("name", C031_AGREEMENT)
def test_031_compat_holds_with_z_moved(monkeypatch, tmp_path, name, k):
    _patch_z(monkeypatch, k)
    c031.test_only_the_listed_strings_change(tmp_path, name)


def test_headroom_covers_the_cases_that_failed_on_staging_ci():
    """The 2 R5 pairs and 12 compat cases staging CI failed on (runs 48576404812, 48576421412) are all above."""
    r5 = {pid for pid, _ in R5_AGREEMENT}
    assert {"R5/mt-bench/fixtures/mtbench_binary.csv", "R5/mt-bench/mt-bench/example.csv"} <= r5
    assert {"messy", "mtbench-binary", "mtbench-binary-gate-pass", "mtbench-binary-groups", "renamed-cols",
            "scale-1to10", "scores-gate", "scores-groups", "small-plain", "v3-groups-reserved",
            "v3-no-disagreement-50", "v3-weights"} <= set(C031_AGREEMENT)


# ----------------------------------------------------------------------------- 3. the labels-needed key

def test_platform_tag_names_this_machine():
    assert mc.platform_tag() == f"{sys.platform}-{platform.machine().lower()}"
    assert mc.EXACT_PLATFORM == "darwin-arm64"


@pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64"
                         and np.__version__ in mc.EXACT_NUMPY),
                    reason="only on the goldens' own numpy and platform")
def test_exact_mode_is_on_where_the_goldens_were_recorded():
    """If the key ever stops matching QA's Mac, labels-needed would silently drop to the band everywhere."""
    assert mc.exact_numpy()


@pytest.mark.parametrize("plat,machine", [("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "x86_64"),
                                          ("win32", "AMD64")])
def test_exact_mode_is_off_on_other_platforms(monkeypatch, plat, machine):
    monkeypatch.setattr(mc.np, "__version__", mc.EXACT_NUMPY[0])
    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert not mc.exact_numpy()
