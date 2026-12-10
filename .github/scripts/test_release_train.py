"""Tests for the release train planner. Run: python -m pytest -q .github/scripts"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import release_train as rt  # noqa: E402

A = "a" * 40
B = "b" * 40
C = "c" * 40
OLD = "0" * 40
D0 = dt.date(2026, 12, 11)


def ist(day: int, hhmm: str) -> dt.datetime:
    h, m = map(int, hhmm.split(":"))
    d = D0 + dt.timedelta(days=day)
    return dt.datetime(d.year, d.month, d.day, h, m, tzinfo=rt.IST)


def manifest(*entries, window=120, package="pkg", d0_version="0.2.0"):
    return {"package": package, "version_file": "src/pkg/__init__.py", "window_minutes": window,
            "d0_version": d0_version, "releases": list(entries)}


def entry(version, commit, day, not_before="19:00", move_tags=None):
    e = {"version": version, "commit": commit, "day": day, "not_before": not_before,
         "notes": f".github/release-notes/v{version}.md", "gate": "https://github.com/woqsi/ops/issues/8"}
    if move_tags is not None:
        e["move_tags"] = move_tags
    return e


class FakeWorld:
    def __init__(self):
        self.commits = {A: "0.3.0", B: "0.3.1", C: "0.4.0", OLD: "0.2.0"}
        self.main = {A, B, C, OLD}
        self.ancestry = [OLD, A, B, C]  # linear history
        self.pypi: set[str] = {"0.2.0"}
        self.d0_upload = D0
        self.tags: dict[str, str] = {}
        self.releases: set[str] = set()
        self.ci: dict[str, list[dict]] = {}

    def commit_exists(self, sha):
        return sha in self.commits

    def on_main(self, sha):
        return sha in self.main

    def file_at(self, sha, path):
        if sha not in self.commits or path != "src/pkg/__init__.py":
            return None
        return f'"""pkg"""\n__version__ = "{self.commits[sha]}"\n'

    def remote_tag_commit(self, tag):
        return self.tags.get(tag)

    def is_ancestor(self, a, b):
        return self.ancestry.index(a) <= self.ancestry.index(b)

    def on_pypi(self, package, version):
        return version in self.pypi

    def pypi_upload_date(self, package, version):
        return self.d0_upload if version in self.pypi else None

    def gh_release_exists(self, tag):
        return tag in self.releases

    def ci_runs(self, sha):
        return self.ci.get(sha, [])

    def release(self, version, sha):  # what a full successful release does
        self.pypi.add(version)
        self.tags[f"v{version}"] = sha
        self.releases.add(f"v{version}")


GOOD_NOTES = "Fixes and a new check.\n\n```bash\npip install -U pkg\n```\n"


def notes_ok(path):
    return GOOD_NOTES


def run(m, now, world=None, d0=D0, hold=False, notes=notes_ok, pretend=False):
    world = world or FakeWorld()
    return rt.plan(rt.parse_manifest(json.dumps(m)), d0, now, hold, world, notes, pretend_unpublished=pretend)


TRAIN = manifest(entry("0.3.0", A, 2, move_tags=["v0"]), entry("0.3.1", B, 2, move_tags=["v0"]),
                 entry("0.4.0", C, 6, "19:30"))


# ---- arming, hold, timing

def test_not_armed_without_d0():
    p = run(TRAIN, ist(2, "19:10"), d0=None)
    assert p.action == "none" and "not armed" in p.reason


def test_hold_pauses_even_when_due():
    p = run(TRAIN, ist(2, "19:10"), hold=True)
    assert p.action == "none" and "paused" in p.reason


def test_before_slot_nothing():
    p = run(TRAIN, ist(2, "18:59"))
    assert p.action == "none" and "next: pkg 0.3.0" in p.reason


def test_ist_utc_boundary():
    # 19:00 IST on D+2 is 13:30 UTC; one minute before must not release.
    now = dt.datetime(2026, 12, 13, 13, 29, tzinfo=dt.timezone.utc)
    assert run(TRAIN, now).action == "none"
    now = dt.datetime(2026, 12, 13, 13, 30, tzinfo=dt.timezone.utc)
    assert run(TRAIN, now).action == "release"


def test_due_at_slot():
    p = run(TRAIN, ist(2, "19:00"))
    assert p.action == "release" and p.entry.version == "0.3.0"
    assert (p.need_tag, p.need_pypi, p.need_release) == (True, True, True)
    assert p.move_tags == ("v0",)


def test_one_release_per_run_then_next():
    w = FakeWorld()
    w.tags["v0"] = OLD
    assert run(TRAIN, ist(2, "19:00"), w).entry.version == "0.3.0"
    w.release("0.3.0", A)
    w.tags["v0"] = A
    p = run(TRAIN, ist(2, "19:10"), w)
    assert p.entry.version == "0.3.1" and p.move_tags == ("v0",)


def test_missed_slot_refuses_never_late():
    with pytest.raises(rt.Refuse, match="missed its slot"):
        run(TRAIN, ist(2, "21:01"))


def test_d0_in_the_past_refuses_instead_of_burst():
    # D0 set a week back: every slot is past. Nothing may go out in a burst.
    w = FakeWorld()
    w.d0_upload = D0 - dt.timedelta(days=7)
    with pytest.raises(rt.Refuse, match="missed"):
        run(TRAIN, ist(2, "19:05"), w, d0=D0 - dt.timedelta(days=7))


def test_d0_moved_later_waits():
    w = FakeWorld()
    w.d0_upload = D0 + dt.timedelta(days=1)
    p = run(TRAIN, ist(2, "19:05"), w, d0=D0 + dt.timedelta(days=1))
    assert p.action == "none"


def test_bad_d0_refuses():
    with pytest.raises(rt.Refuse):
        rt.parse_d0("11-12-2026")
    with pytest.raises(rt.Refuse):
        rt.parse_d0("2026-02-30")
    assert rt.parse_d0("  ") is None


def test_naive_now_refused():
    with pytest.raises(rt.Refuse):
        rt.parse_now("2026-12-13T19:00:00")


# ---- refusals on the commit

def test_version_mismatch_refuses():
    w = FakeWorld()
    w.commits[A] = "0.3.1"
    with pytest.raises(rt.Refuse, match="says '0.3.1'"):
        run(TRAIN, ist(2, "19:00"), w)


def test_unmerged_commit_waits_then_misses():
    w = FakeWorld()
    w.main.discard(A)
    p = run(TRAIN, ist(2, "19:00"), w)
    assert p.action == "none" and "not on main yet" in p.reason
    with pytest.raises(rt.Refuse, match="missed"):
        run(TRAIN, ist(2, "21:01"), w)


def test_tag_exists_but_commit_left_main_refuses():
    w = FakeWorld()
    w.main.discard(A)
    w.tags["v0.3.0"] = A
    with pytest.raises(rt.Refuse, match="not on main"):
        run(TRAIN, ist(2, "19:00"), w)


def test_missing_commit_refuses():
    w = FakeWorld()
    del w.commits[A]
    with pytest.raises(rt.Refuse, match="does not exist"):
        run(TRAIN, ist(2, "19:00"), w)


def test_tag_on_other_commit_refuses():
    w = FakeWorld()
    w.tags["v0.3.0"] = C
    with pytest.raises(rt.Refuse, match="already exists"):
        run(TRAIN, ist(2, "19:00"), w)


def test_tag_on_same_commit_resumes():
    w = FakeWorld()
    w.tags["v0.3.0"] = A
    p = run(TRAIN, ist(2, "19:20"), w)
    assert p.action == "release" and not p.need_tag and p.need_pypi


def test_published_outside_train_refuses():
    w = FakeWorld()
    w.pypi.add("0.3.0")
    with pytest.raises(rt.Refuse, match="outside the train"):
        run(TRAIN, ist(2, "19:00"), w)


def test_resume_after_pypi_without_release_even_after_window():
    w = FakeWorld()
    w.tags["v0.3.0"] = A
    w.pypi.add("0.3.0")
    p = run(TRAIN, ist(2, "23:30"), w)
    assert p.action == "release" and (p.need_tag, p.need_pypi, p.need_release) == (False, False, True)


def test_tag_pushed_but_upload_never_finished_after_window_refuses():
    w = FakeWorld()
    w.tags["v0.3.0"] = A
    with pytest.raises(rt.Refuse, match="upload never finished"):
        run(TRAIN, ist(2, "21:30"), w)


def test_red_ci_refuses():
    w = FakeWorld()
    w.ci[A] = [{"status": "completed", "conclusion": "failure", "created_at": "2026-12-12T10:00:00Z",
                "run_attempt": 1, "html_url": "u"}]
    with pytest.raises(rt.Refuse, match="concluded failure"):
        run(TRAIN, ist(2, "19:00"), w)


def test_latest_ci_attempt_wins():
    w = FakeWorld()
    w.ci[A] = [{"status": "completed", "conclusion": "failure", "created_at": "2026-12-12T10:00:00Z",
                "run_attempt": 1, "html_url": "u"},
               {"status": "completed", "conclusion": "success", "created_at": "2026-12-12T10:00:00Z",
                "run_attempt": 2, "html_url": "u"}]
    assert run(TRAIN, ist(2, "19:00"), w).action == "release"


def test_ci_in_progress_waits():
    w = FakeWorld()
    w.ci[A] = [{"status": "in_progress", "conclusion": None, "created_at": "2026-12-12T10:00:00Z",
                "run_attempt": 1, "html_url": "u"}]
    p = run(TRAIN, ist(2, "19:00"), w)
    assert p.action == "none" and "waiting" in p.reason


def test_order_enforced_by_scan():
    # 0.3.0 missed; 0.3.1 must not slip out ahead of it.
    with pytest.raises(rt.Refuse, match="0.3.0 missed"):
        run(TRAIN, ist(2, "22:00"))


def test_v0_never_moves_backwards_or_sideways():
    w = FakeWorld()
    w.tags["v0"] = C  # already ahead
    p = run(TRAIN, ist(2, "19:00"), w)
    assert p.move_tags == ()  # satisfied: v0 is at a later commit
    w2 = FakeWorld()
    w2.tags["v0"] = "d" * 40
    w2.ancestry.append("d" * 40)
    w2.ancestry = [OLD, A, B, C]  # d is not related
    w2.is_ancestor = lambda a, b: False
    with pytest.raises(rt.Refuse, match="sideways or backwards"):
        run(TRAIN, ist(2, "19:00"), w2)


def test_all_done():
    w = FakeWorld()
    for v, s in (("0.3.0", A), ("0.3.1", B), ("0.4.0", C)):
        w.release(v, s)
    w.tags["v0"] = C
    p = run(TRAIN, ist(9, "19:00"), w)
    assert p.action == "none" and "every release" in p.reason


def test_fully_released_entry_after_window_is_fine():
    w = FakeWorld()
    w.release("0.3.0", A)
    w.tags["v0"] = A
    # D+3: 0.3.0 is fully out and passes; 0.3.1's slot (D+2 19:00) never started, so refuse loudly.
    with pytest.raises(rt.Refuse, match="0.3.1 missed"):
        run(TRAIN, ist(3, "19:00"), w)


# ---- notes

@pytest.mark.parametrize("text", [None, "", "   \n", "New: VERIFY-AT-GATE numbers", "MCPTOOL 0.1.0", "TBD",
                                  "LAUNCHDATE\nbody", "Draft GitHub release notes\n\nbody", "## 0.3.0 (unreleased)"])
def test_bad_notes_refuse(text):
    with pytest.raises(rt.Refuse):
        run(TRAIN, ist(2, "19:00"), notes=lambda p: text)


# ---- manifest validation

@pytest.mark.parametrize("bad", [
    manifest(entry("0.3", A, 2)),
    manifest(entry("0.3.0", A[:7], 2)),
    manifest(entry("0.3.0", A.upper(), 2)),
    manifest(entry("0.3.0", A, -1)),
    manifest(entry("0.3.0", A, True)),
    manifest(entry("0.3.0", A, 2, "7pm")),
    manifest(entry("0.3.0", A, 2, "24:00")),
    manifest(entry("0.3.0", A, 2, move_tags=["latest"])),
    manifest(entry("0.3.0", A, 2), entry("0.3.0", B, 3)),
    manifest(entry("0.4.0", C, 2), entry("0.3.0", A, 3)),
    manifest(entry("0.3.0", A, 3), entry("0.4.0", C, 2)),
    manifest(entry("0.3.0", A, 2), window=5),
    {**manifest(), "extra": 1},
    {"package": "Pkg", "version_file": "x", "releases": []},
    {"package": "pkg", "version_file": "../x", "releases": []},
])
def test_bad_manifests_refused(bad):
    with pytest.raises(rt.Refuse):
        rt.parse_manifest(json.dumps(bad))


def test_notes_path_pinned():
    e = entry("0.3.0", A, 2)
    e["notes"] = "../../etc/passwd"
    with pytest.raises(rt.Refuse, match="notes must be"):
        rt.parse_manifest(json.dumps(manifest(e)))


def test_unknown_entry_key_refused():
    e = entry("0.3.0", A, 2)
    e["force"] = True
    with pytest.raises(rt.Refuse, match="unknown keys"):
        rt.parse_manifest(json.dumps(manifest(e)))


def test_empty_manifest_is_noop():
    assert run(manifest(), ist(2, "19:00")).action == "none"


# ---- pretend (dry-run rehearsal)

def test_pretend_unpublished_rehearses_a_released_version():
    w = FakeWorld()
    w.release("0.3.0", A)
    p = run(manifest(entry("0.3.0", A, 2)), ist(2, "19:00"), w, pretend=True)
    assert p.action == "release" and p.need_pypi


# ---- CLI guards

def test_cli_refuses_overrides_outside_dry_run(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    m = tmp_path / "m.json"
    m.write_text(json.dumps(manifest()))
    assert rt.main(["--manifest", str(m), "--now", "2026-12-13T19:00:00+05:30", "--d0", "2026-12-11"]) == 1
    assert rt.main(["--manifest", str(m), "--pretend-unpublished"]) == 1
    assert rt.main(["--manifest", str(m), "--manifest-json", "{}"]) == 1
    assert rt.main(["--manifest", str(m), "--d0", "2026-12-11"]) == 0


# ---- D0 cross-check (QA round 1)

def test_d0_set_a_day_early_refuses():
    w = FakeWorld()
    w.d0_upload = D0 + dt.timedelta(days=1)  # D0 really shipped a day later than LAUNCH_D0 says
    with pytest.raises(rt.Refuse, match="LAUNCH_D0 must be the day D0 actually shipped"):
        run(TRAIN, ist(2, "19:00"), w)


def test_d0_version_not_on_pypi_waits():
    w = FakeWorld()
    w.pypi.discard("0.2.0")
    p = run(TRAIN, ist(2, "19:00"), w)
    assert p.action == "none" and "not on PyPI yet" in p.reason


@pytest.mark.parametrize("gate", [None, "", "https://github.com/woqsi/judgeproof/issues/8",
                                  "http://github.com/woqsi/ops/issues/8", "https://github.com/woqsi/ops/issues/8x"])
def test_gate_link_required(gate):
    e = entry("0.3.0", A, 2)
    if gate is None:
        del e["gate"]
    else:
        e["gate"] = gate
    with pytest.raises(rt.Refuse, match="gate"):
        rt.parse_manifest(json.dumps(manifest(e)))


def test_entry_not_newer_than_d0_version_refused():
    with pytest.raises(rt.Refuse, match="newer than d0_version"):
        rt.parse_manifest(json.dumps(manifest(entry("0.2.0", OLD, 1))))


def test_missing_d0_version_refused():
    m = manifest(entry("0.3.0", A, 2))
    del m["d0_version"]
    with pytest.raises(rt.Refuse, match="d0_version"):
        rt.parse_manifest(json.dumps(m))


def test_unknown_pypi_index_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("PYPI_INDEX", "evil.example")
    m = tmp_path / "m.json"
    m.write_text(json.dumps(manifest()))
    assert rt.main(["--manifest", str(m), "--d0", "2026-12-11"]) == 1
