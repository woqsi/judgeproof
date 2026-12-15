# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""0.3.1 against 0.3.0: nothing but the listed strings changes (woqsi/ops#45, contract 2.6 as amended, and
acceptance criterion 5).

The golden file holds what 0.3.0 (sprint2/attack @ 01e9ca8) wrote for 80 command lines: every `agreement`,
`labels-needed` and `position-bias` line QA used for 0.2.0, the 0.3.0 additions, and `input check` (default and
strict) on every answer-keyed request in the corpus. 0.3.1 must give the same exit codes and the same JSON and
terminal output, except:
  (a) the no-disagreement warning (now counted in items; new sentence at n_items <= 6);
  (b) a new `position-bias` tail warning when reps < 2000;
  (c) `agreement`'s tail-warning number where the tail count isn't whole (rounded down);
  (d) the `detail` of an unmatched (MISSING) user message or final reply in `input check`;
  and `judgeproof_version`.
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

from .qa.cli import judgeproof
from .qa.floats import same
from .qa.mc import exact_numpy, mc_problems

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests/corpus/compat031/golden_0.3.0.json").read_text(encoding="utf-8"))["commands"]

NO_DISAGREEMENT = re.compile(r"^no disagreements at all\b")
TAIL = re.compile(r"^only \d+ resamples in each tail of the CI\b")
NUMBER = re.compile(r"\d+(\.\d+)?")
JSON_PATH = "<--json path>"        # what the golden's "wrote <file>" line holds (build.py), not a local path
LOCAL_PATH = re.compile(r"/(Users|home)/[^/\s\"]+/|[A-Za-z]:\\\\Users\\\\")


def _allowed_warning(w: str) -> bool:
    return bool(NO_DISAGREEMENT.match(w) or TAIL.match(w))


def _strip(obj, path="$"):
    """The JSON with the allowed-to-change strings taken out, plus the list of what was taken out."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "judgeproof_version":
                continue
            if k == "warnings" and isinstance(v, list):
                out[k] = [w for w in v if not (isinstance(w, str) and _allowed_warning(w))]
                continue
            out[k] = _strip(v, f"{path}.{k}")
        if obj.get("part") in ("user", "reply") and obj.get("level") == "MISSING" and "detail" in out:
            out["detail"] = "<may change: (d)>"
        return out
    if isinstance(obj, list):
        return [_strip(v, f"{path}[{n}]") for n, v in enumerate(obj)]
    return obj


def _allowed_line(line: str) -> bool:
    s = line.strip()
    if s.startswith("warning:") and _allowed_warning(s[len("warning:"):].strip()):
        return True
    return bool(re.search(r"(user message|final reply) \(step \d+\)", s) and "MISSING" in s)


def _no_disagreement_present(obj):
    """Where the 0.3.0 report had a no-disagreement warning, 0.3.1 must still have one (only its text may move)."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "warnings" and isinstance(v, list):
                found.append(any(isinstance(w, str) and NO_DISAGREEMENT.match(w) for w in v))
            else:
                found += _no_disagreement_present(v)
    elif isinstance(obj, list):
        for v in obj:
            found += _no_disagreement_present(v)
    return found


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_only_the_listed_strings_change(tmp_path, name):
    g = GOLDEN[name]
    out = tmp_path / "out.json"
    r = judgeproof(*g["argv"], "--json", out, cwd=ROOT)
    assert r.crash is None, r.explain()
    assert r.code == g["exit"], f"exit {r.code}, 0.3.0 gave {g['exit']}\n{r.explain()}"
    data = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
    assert (data is None) == (g["json"] is None)
    simulated = g["argv"][0] == "labels-needed" and not exact_numpy()
    if simulated:
        # labels-needed is a simulation: on another numpy than the golden's, its numbers are compared within the
        # command's own Monte Carlo error (woqsi/ops#98, tests/qa/mc.py); keys and text stay exact.
        assert set(_strip(data)) == set(_strip(g["json"])), "labels-needed report keys changed"
        problems = mc_problems(data, g["json"], g["argv"])
        assert not problems, "\n".join(problems)
    elif data is not None:
        # A float may differ in its last bits between CPython builds (tests/qa/floats.py, woqsi/ops#113).
        assert same(_strip(data), _strip(g["json"])), "a JSON value other than the listed strings changed"
        assert _no_disagreement_present(data) == _no_disagreement_present(g["json"]), \
            "the no-disagreement warning appeared or disappeared (only its text may change)"
    old = [ln for ln in g["stdout"].splitlines() if not _allowed_line(ln)]
    stdout = r.stdout.replace(f"wrote {out}", f"wrote {JSON_PATH}")     # the --json path differs per run
    new = [ln for ln in stdout.splitlines() if not _allowed_line(ln)]
    if simulated:   # the numbers were checked above, within the band; the text around them stays exact
        old, new = [NUMBER.sub("#", ln) for ln in old], [NUMBER.sub("#", ln) for ln in new]
    assert new == old, "a terminal line other than the listed strings changed:\n" + "\n".join(
        f"- {a}\n+ {b}" for a, b in zip(old, new) if a != b)[:2000]


def test_golden_names_no_local_path():
    """The golden is published with the tests: it must not record where it was made (woqsi/ops#113)."""
    raw = (ROOT / "tests/corpus/compat031/golden_0.3.0.json").read_text(encoding="utf-8")
    assert str(ROOT) not in raw
    assert not LOCAL_PATH.search(raw), "the golden records a local path"
    assert sum(c["stdout"].count(f"wrote {JSON_PATH}") for c in GOLDEN.values()) == 32
