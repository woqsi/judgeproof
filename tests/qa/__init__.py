# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""QA helpers for the 0.2.0 input-check suite.

Everything here is written from the sprint contract (CLI flags, exit codes,
the JSON report) and never imports judgeproof internals. The only entry point
into judgeproof is `judgeproof.cli.main`, called in-process by `cli.py`.
"""
