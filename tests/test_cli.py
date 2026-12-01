# MIT License. Copyright (c) 2026 Woq. See LICENSE.
import subprocess
import sys

import judgeproof


def test_version_and_help():
    out = subprocess.run([sys.executable, "-m", "judgeproof", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == f"judgeproof {judgeproof.__version__}"
    out = subprocess.run([sys.executable, "-m", "judgeproof", "-h"], capture_output=True, text=True)
    for cmd in ("agreement", "labels-needed", "input", "position-bias", "capture"):
        assert cmd in out.stdout


def test_no_command_is_usage_error():
    out = subprocess.run([sys.executable, "-m", "judgeproof"], capture_output=True, text=True)
    assert out.returncode == 2
