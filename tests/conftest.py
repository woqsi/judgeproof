# MIT License. Copyright (c) 2026 Woq. See LICENSE.
import json
import pathlib

import pytest

from judgeproof.cli import main

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
CAPTURES = FIXTURES / "captures"
RUN = FIXTURES / "support_run.json"


@pytest.fixture
def cli(capsys):
    """Run the CLI in-process; return (exit code, stdout, stderr)."""
    def _run(*argv):
        code = main([str(a) for a in argv])
        out, err = capsys.readouterr()
        return code, out, err
    return _run


def packets(route):
    return sorted((CAPTURES / route).glob("*.request.json"))


def routes():
    return json.loads((FIXTURES / "routes.json").read_text())
