# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.3.1 item 3: a pip user can try both checks from the README alone (woqsi/ops#45, proposal 2.3 as amended:
reply O2 / QA item 3; acceptance criterion 3).

- The README's download lines are `curl -LO` of raw URLs pinned to the release tag:
  https://raw.githubusercontent.com/woqsi/judgeproof/v<__version__>/<path>
- every path exists in the repo tree; the tag equals `judgeproof.__version__`;
- each downloaded filename is the one the following `judgeproof` command uses (the capture file is exactly
  `0005-chat_completions.request.json`, not the `.meta.json` next to it);
- the README's blocks run in an empty folder against local copies of those files (offline) and print
  87.4% / kappa 0.352 for `agreement` and "9 check(s) failed" for the Inspect example.
After tagging, the release gate `curl`s the same URLs once from a clean folder (plan 5); that step is not here.
"""
from __future__ import annotations

import pathlib
import re
import shlex
import shutil
import subprocess

import pytest

import judgeproof

from .qa.cli import judgeproof as run_cli

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RAW = re.compile(r"https://raw\.githubusercontent\.com/woqsi/judgeproof/(?P<ref>[^/\s]+)/(?P<path>[^\s\"')`]+)")


def _blocks():
    """Shell code blocks that download with curl, as lists of lines."""
    out, block, lang = [], None, None
    for ln in README.splitlines():
        if ln.strip().startswith("```"):
            if block is None:
                block, lang = [], ln.strip()[3:].strip()
            else:
                if lang in ("", "bash", "sh", "shell", "console") and any(x.startswith("curl ") for x in block):
                    out.append(block)
                block = None
            continue
        if block is not None and ln.strip():
            block.append(ln.strip())
    return out


def _curl_urls(block):
    urls = []
    for ln in block:
        if ln.startswith("curl "):
            urls += [m for m in RAW.finditer(ln)]
    return urls


def _tracked():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout
        return set(out.splitlines())
    except (OSError, subprocess.CalledProcessError):
        return None


BLOCKS = _blocks()


def test_readme_has_download_blocks_for_both_checks():
    assert len(BLOCKS) >= 2, "a curl block for `agreement` and one for `input check` (contract 2.3)"
    cmds = " ".join(" ".join(b) for b in BLOCKS)
    assert "judgeproof agreement" in cmds and "judgeproof input check" in cmds


def test_every_curl_url_is_pinned_to_this_release_tag():
    urls = [u for b in BLOCKS for u in _curl_urls(b)]
    assert len(urls) >= 3, "the MT-Bench CSV, the sample run and the Inspect request"
    for u in urls:
        assert u["ref"] == f"v{judgeproof.__version__}", \
            f"{u.group(0)}: pinned to {u['ref']!r}, must be the release tag v{judgeproof.__version__} (not main)"


def test_every_curl_path_exists_in_the_repo():
    tracked = _tracked()
    for b in BLOCKS:
        for u in _curl_urls(b):
            path = u["path"]
            assert (ROOT / path).is_file(), f"{path} is not in the repo"
            if tracked is not None:
                assert path in tracked, f"{path} exists but isn't tracked by git (it won't be on GitHub)"


def test_curl_filenames_are_the_ones_the_commands_use():
    for b in BLOCKS:
        names = [pathlib.PurePosixPath(u["path"]).name for u in _curl_urls(b)]
        cmds = " ".join(ln for ln in b if ln.startswith("judgeproof "))
        for name in names:
            assert name in cmds, f"`curl -LO` saves {name!r}, but the command doesn't use it: {cmds!r}"


def test_the_inspect_capture_is_the_request_not_the_meta_file():
    names = [pathlib.PurePosixPath(u["path"]).name for b in BLOCKS for u in _curl_urls(b)]
    assert "0005-chat_completions.request.json" in names
    assert not any(n.endswith(".meta.json") for n in names), "the .meta.json gives 11 failed checks, not 9"


TRY_IT_FILES = ("examples/mt-bench/example_stronger_weaker.csv", "examples/five-tools/run/support_run.json",
                "examples/five-tools/captures/inspect-default/0005-chat_completions.request.json")


def test_no_blob_links_to_the_try_it_files():
    """A GitHub `blob/` link is an HTML page, not the file: the download text for the try-it files must use raw
    URLs (contract 2.3). Other "view the example" links are not download instructions."""
    bad = [m for m in re.findall(r"https://github\.com/woqsi/judgeproof/blob/[^)\s]+", README)
           if any(m.endswith(f) for f in TRY_IT_FILES)]
    assert not bad, f"download links that are HTML pages: {bad}"


@pytest.mark.parametrize("which", ["agreement", "input check"])
def test_readme_blocks_run_offline_in_an_empty_folder(tmp_path, which):
    block = next((b for b in BLOCKS if any(ln.startswith(f"judgeproof {which}") for ln in b)), None)
    assert block is not None, f"no curl block for `judgeproof {which}`"
    for u in _curl_urls(block):                       # what `curl -LO` would save, copied from the repo
        shutil.copy(ROOT / u["path"], tmp_path / pathlib.PurePosixPath(u["path"]).name)
    outputs = []
    for ln in block:
        if ln.startswith("judgeproof "):
            argv = shlex.split(ln)[1:]
            r = run_cli(*argv, cwd=tmp_path)
            assert r.crash is None, r.explain()
            outputs.append(r.stdout)
    text = "\n".join(outputs)
    if which == "agreement":
        assert "87.4%" in text and "kappa: 0.352" in text, text[:800]
    else:
        assert "9 check(s) failed" in text, text[-800:]
