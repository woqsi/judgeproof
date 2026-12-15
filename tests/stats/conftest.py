# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Statistics tests (plan 4.6, amended on woqsi/ops#8).

Tests marked `slow` are the nightly-sized runs (full cross-check counts, the full coverage and
lower-tail grid). They are skipped unless JUDGEPROOF_SLOW=1 is set:

    JUDGEPROOF_SLOW=1 python -m pytest tests/stats -m slow -s

Set JUDGEPROOF_STATS_OUT=path to have the simulations write their tables to that file as well.
"""
import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: nightly-sized statistics run; needs JUDGEPROOF_SLOW=1")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("JUDGEPROOF_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="nightly-sized; set JUDGEPROOF_SLOW=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
