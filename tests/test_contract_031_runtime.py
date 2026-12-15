# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.3.1 item 5 and the numpy-2 finding (woqsi/ops#45 decision; woqsi/ops#8, QA 7 Dec).

- No RuntimeWarning from `agreement`, `position-bias` or `labels-needed`. numpy 2 on macOS arm64 raises spurious
  "divide by zero / overflow / invalid value encountered in matmul" on finite matrix products; judgeproof must
  not let them reach the user. Meaningful on numpy >= 2 (the gate runs it in the Python 3.10 env, which has
  numpy 2.2); on numpy 1.x it passes trivially, which the test says.
- On Python 3.10 the settings file is read through `tomli` (the 0.3.1 item 5 gate check).
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest

from .qa.agree import panel_items, wide, wide_flags, write_config
from .qa.cli import judgeproof
from .test_contract_031_warnings import ROOT, SW, SWAPS

DATA = ROOT / "tests/corpus/agreement/data"


def _commands(tmp_path):
    panel = wide(tmp_path / "panel.csv", panel_items(300, humans=2, seed=3))
    return {
        "agreement": ["agreement", SW, "--min-kappa", "0.3"],
        "agreement-weights-groups": ["agreement", DATA / "scores_1to5.csv", "--weights", "quadratic",
                                     "--label-order", "1,2,3,4,5", "--group", "category"],
        "agreement-panel": ["agreement", panel, *wide_flags(2), "--within-humans", "0.2", "--gate-basis", "lower",
                            "--min-recall", "fail=0.5"],
        "agreement-tiny": ["agreement", DATA / "small_plain.csv", "--group", "id"],
        "position-bias": ["position-bias", SWAPS, "--max-flip-rate", "0.5"],
        "labels-needed": ["labels-needed", "--kappa", "0.6", "--minority", "0.2", "--sims", "40", "--reps", "300"],
        "labels-needed-pilot": ["labels-needed", "--pilot", SW, "--sims", "40", "--reps", "300"],
    }


@pytest.mark.parametrize("name", ["agreement", "agreement-weights-groups", "agreement-panel", "agreement-tiny",
                                  "position-bias", "labels-needed", "labels-needed-pilot"])
def test_no_runtime_warnings(tmp_path, name):
    argv = _commands(tmp_path)[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = judgeproof(*argv, cwd=tmp_path)
    assert r.crash is None and r.code in (0, 1), r.explain()
    runtime = sorted({f"{w.filename}:{w.lineno}: {w.message}" for w in caught if issubclass(w.category, RuntimeWarning)})
    assert not runtime, f"numpy {np.__version__}: RuntimeWarning reached the user:\n" + "\n".join(runtime)
    assert "RuntimeWarning" not in r.stderr


def test_numpy_version_noted():
    """Not a check: says which numpy the warning tests above ran on (they only bite on numpy 2)."""
    major = int(np.__version__.split(".")[0])
    if major < 2:
        pytest.skip(f"numpy {np.__version__}: the matmul warnings appear on numpy 2; run in the Python 3.10 env")


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="tomli is the TOML reader only on Python 3.10")
def test_settings_are_read_through_tomli_on_310(tmp_path):
    import judgeproof.settings as settings

    assert settings.tomllib.__name__ == "tomli"
    write_config(tmp_path, {"agreement": {"min_kappa": 0.9}})
    r = judgeproof("agreement", SW, cwd=tmp_path)
    assert r.code == 1, "the file's min_kappa gate ran (read through tomli)\n" + r.explain()
