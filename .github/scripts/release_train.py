#!/usr/bin/env python3
"""Release train planner (woqsi/ops#113).

Decides, at a given moment, whether one pre-agreed release is due, and refuses
(exit 1) on anything that does not match the manifest exactly. It only reads:
git, the GitHub API (read-only token) and PyPI's JSON API. The publish jobs in
publish.yml do the writing, and each re-checks its own step.

Stdlib only, so it runs on any runner Python without installing anything.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), "IST")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
GATE_RE = re.compile(r"^https://github\.com/woqsi/ops/issues/\d+(#issuecomment-\d+)?$")
PYPI_BASES = {"pypi": "https://pypi.org", "testpypi": "https://test.pypi.org"}
ALLOWED_MOVE_TAGS = {"v0"}
# Words that must never reach a public release page (launch copy rules).
FORBIDDEN_NOTE_MARKERS = ("VERIFY-AT-GATE", "MCPTOOL", "LAUNCHDATE", "pending gate", "TODO", "TBD", "XXX", "unreleased")
MAX_DAY = 60
DEFAULT_WINDOW_MIN = 120


class Refuse(Exception):
    """A check failed: nothing may be released. The run goes red."""


@dataclasses.dataclass(frozen=True)
class Entry:
    version: str
    commit: str
    day: int
    not_before: str
    notes: str
    move_tags: tuple[str, ...]
    gate: str

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    def slot(self, d0: dt.date) -> dt.datetime:
        h, m = (int(x) for x in self.not_before.split(":"))
        day = d0 + dt.timedelta(days=self.day)
        return dt.datetime(day.year, day.month, day.day, h, m, tzinfo=IST)


@dataclasses.dataclass(frozen=True)
class Manifest:
    package: str
    version_file: str
    window_minutes: int
    d0_version: str
    releases: tuple[Entry, ...]


def _vkey(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def parse_manifest(raw: str) -> Manifest:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise Refuse(f"manifest is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise Refuse("manifest must be a JSON object")
    allowed_top = {"package", "version_file", "window_minutes", "d0_version", "releases", "$comment"}
    extra = set(data) - allowed_top
    if extra:
        raise Refuse(f"manifest has unknown keys: {sorted(extra)}")
    pkg = data.get("package")
    if not isinstance(pkg, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", pkg or ""):
        raise Refuse("manifest 'package' must be a lowercase PyPI name")
    vfile = data.get("version_file")
    if not isinstance(vfile, str) or ".." in vfile or vfile.startswith("/"):
        raise Refuse("manifest 'version_file' must be a relative path inside the repo")
    window = data.get("window_minutes", DEFAULT_WINDOW_MIN)
    if not isinstance(window, int) or isinstance(window, bool) or not 10 <= window <= 360:
        raise Refuse("manifest 'window_minutes' must be an integer from 10 to 360")
    d0v = data.get("d0_version")
    if not isinstance(d0v, str) or not VERSION_RE.fullmatch(d0v):
        raise Refuse("manifest 'd0_version' must be the version released on D0, like 0.2.0")
    rels = data.get("releases")
    if not isinstance(rels, list):
        raise Refuse("manifest 'releases' must be a list")
    entries: list[Entry] = []
    allowed_entry = {"version", "commit", "day", "not_before", "notes", "move_tags", "gate"}
    for i, r in enumerate(rels):
        where = f"releases[{i}]"
        if not isinstance(r, dict):
            raise Refuse(f"{where} must be an object")
        extra = set(r) - allowed_entry
        if extra:
            raise Refuse(f"{where} has unknown keys: {sorted(extra)}")
        v, c, d, nb, notes = r.get("version"), r.get("commit"), r.get("day"), r.get("not_before"), r.get("notes")
        mt = r.get("move_tags", [])
        if not isinstance(v, str) or not VERSION_RE.fullmatch(v):
            raise Refuse(f"{where}.version must look like 1.2.3, got {v!r}")
        if not isinstance(c, str) or not SHA_RE.fullmatch(c):
            raise Refuse(f"{where}.commit must be a full 40-character lowercase SHA, got {c!r}")
        if not isinstance(d, int) or isinstance(d, bool) or not 0 <= d <= MAX_DAY:
            raise Refuse(f"{where}.day must be an integer from 0 to {MAX_DAY}, got {d!r}")
        if not isinstance(nb, str) or not TIME_RE.fullmatch(nb):
            raise Refuse(f"{where}.not_before must be HH:MM (IST), got {nb!r}")
        expected_notes = f".github/release-notes/v{v}.md"
        if notes != expected_notes:
            raise Refuse(f"{where}.notes must be {expected_notes!r}, got {notes!r}")
        if not isinstance(mt, list) or not all(isinstance(t, str) for t in mt) or set(mt) - ALLOWED_MOVE_TAGS:
            raise Refuse(f"{where}.move_tags may only contain {sorted(ALLOWED_MOVE_TAGS)}")
        gate = r.get("gate")
        if not isinstance(gate, str) or not GATE_RE.fullmatch(gate):
            raise Refuse(f"{where}.gate must link the QA gate record (https://github.com/woqsi/ops/issues/N), "
                         f"got {gate!r}")
        if _vkey(v) <= _vkey(d0v):
            raise Refuse(f"{where}.version {v} must be newer than d0_version {d0v}")
        entries.append(Entry(v, c, d, nb, notes, tuple(mt), gate))
    versions = [e.version for e in entries]
    if len(set(versions)) != len(versions):
        raise Refuse("manifest lists a version twice")
    if versions != sorted(versions, key=_vkey):
        raise Refuse("manifest releases must be in ascending version order")
    keys = [(e.day, e.not_before) for e in entries]
    if keys != sorted(keys):
        raise Refuse("manifest releases must be in time order (day, then not_before)")
    return Manifest(pkg, vfile, window, d0v, tuple(entries))


def parse_d0(raw: str | None) -> dt.date | None:
    if raw is None or raw.strip() == "":
        return None
    raw = raw.strip()
    if not DATE_RE.fullmatch(raw):
        raise Refuse(f"LAUNCH_D0 must be YYYY-MM-DD, got {raw!r}")
    try:
        return dt.date.fromisoformat(raw)
    except ValueError:
        raise Refuse(f"LAUNCH_D0 is not a real date: {raw!r}") from None


def parse_now(raw: str | None) -> dt.datetime:
    if not raw:
        return dt.datetime.now(dt.timezone.utc)
    try:
        t = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise Refuse(f"'now' must be an ISO time with an offset, got {raw!r}") from None
    if t.tzinfo is None:
        raise Refuse(f"'now' must carry a UTC offset, got {raw!r}")
    return t


# ---------------------------------------------------------------- world access

class World:
    """Everything the planner reads from outside. Tests replace it with a fake."""

    def __init__(self, repo: str, token: str | None, remote: str = "origin", pypi_base: str = PYPI_BASES["pypi"]):
        self.repo, self.token, self.remote, self.pypi_base = repo, token, remote, pypi_base

    # git
    def _git(self, *args: str) -> str:
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout

    def commit_exists(self, sha: str) -> bool:
        r = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
        return r.returncode == 0

    def on_main(self, sha: str) -> bool:
        r = subprocess.run(["git", "merge-base", "--is-ancestor", sha, f"{self.remote}/main"], capture_output=True)
        return r.returncode == 0

    def file_at(self, sha: str, path: str) -> str | None:
        r = subprocess.run(["git", "show", f"{sha}:{path}"], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None

    def remote_tag_commit(self, tag: str) -> str | None:
        """The commit a remote tag points at (peeled), or None if there is no such tag."""
        out = self._git("ls-remote", "--tags", self.remote, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}")
        plain = peeled = None
        for line in out.splitlines():
            sha, ref = line.split("\t")
            if ref.endswith("^{}"):
                peeled = sha
            else:
                plain = sha
        return peeled or plain

    def is_ancestor(self, a: str, b: str) -> bool:
        r = subprocess.run(["git", "merge-base", "--is-ancestor", a, b], capture_output=True)
        return r.returncode == 0

    # http
    def _get(self, url: str, auth: bool) -> tuple[int, dict | None]:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "release-train"})
        if auth and self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            raise Refuse(f"GET {url} failed: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise Refuse(f"GET {url} failed: {e}") from None

    def on_pypi(self, package: str, version: str) -> bool:
        code, _ = self._get(f"{self.pypi_base}/pypi/{package}/{version}/json", auth=False)
        return code == 200

    def pypi_upload_date(self, package: str, version: str) -> dt.date | None:
        """The IST date of the first file uploaded for this version, or None if it isn't on PyPI."""
        code, data = self._get(f"{self.pypi_base}/pypi/{package}/{version}/json", auth=False)
        if code != 200 or not data:
            return None
        times = [u.get("upload_time_iso_8601") for u in data.get("urls", []) if u.get("upload_time_iso_8601")]
        if not times:
            return None
        first = min(dt.datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times)
        return first.astimezone(IST).date()

    def gh_release_exists(self, tag: str) -> bool:
        code, _ = self._get(f"https://api.github.com/repos/{self.repo}/releases/tags/{tag}", auth=True)
        return code == 200

    def ci_runs(self, sha: str) -> list[dict]:
        code, data = self._get(
            f"https://api.github.com/repos/{self.repo}/actions/runs?head_sha={sha}&per_page=100", auth=True)
        runs = (data or {}).get("workflow_runs", [])
        return [r for r in runs if r.get("path", "").split("@")[0] == ".github/workflows/ci.yml"]


# ---------------------------------------------------------------- the planner

@dataclasses.dataclass
class Plan:
    action: str                      # "none" | "release"
    reason: str
    entry: Entry | None = None
    need_tag: bool = False
    need_pypi: bool = False
    need_release: bool = False
    move_tags: tuple[str, ...] = ()


def read_version(text: str) -> str | None:
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.M)
    return m.group(1) if m else None


def _tag_at_or_after(world: World, tag: str, commit: str) -> bool:
    cur = world.remote_tag_commit(tag)
    return cur is not None and (cur == commit or world.is_ancestor(commit, cur))


def check_notes(text: str | None, entry: Entry) -> None:
    if text is None or not text.strip():
        raise Refuse(f"{entry.notes} is missing or empty on main")
    for marker in FORBIDDEN_NOTE_MARKERS:
        if marker in text:
            raise Refuse(f"{entry.notes} still contains {marker!r}")
    first = text.strip().splitlines()[0]
    if re.match(r"(?i)\W*draft\b", first):
        raise Refuse(f"{entry.notes} still starts with a draft heading: {first[:60]!r}")


def check_ci(world: World, entry: Entry) -> str | None:
    """None if CI on the commit is acceptable; a reason to wait otherwise. Refuses on red."""
    runs = world.ci_runs(entry.commit)
    if not runs:
        return None  # no earlier run: the release run's own CI job decides
    latest = max(runs, key=lambda r: (r.get("created_at", ""), r.get("run_attempt", 0)))
    if latest.get("status") != "completed":
        return f"CI run {latest.get('html_url')} on {entry.commit[:7]} is still {latest.get('status')}"
    if latest.get("conclusion") != "success":
        raise Refuse(f"latest CI run on {entry.commit[:7]} concluded {latest.get('conclusion')}: {latest.get('html_url')}")
    return None


def plan(manifest: Manifest, d0: dt.date | None, now: dt.datetime, hold: bool, world: World,
         notes_reader, pretend_unpublished: bool = False) -> Plan:
    if hold:
        return Plan("none", "RELEASE_TRAIN_HOLD is set: the train is paused")
    if d0 is None:
        return Plan("none", "LAUNCH_D0 is not set: the train is not armed")
    if not manifest.releases:
        return Plan("none", "the manifest lists no releases")
    if not pretend_unpublished:
        shipped = world.pypi_upload_date(manifest.package, manifest.d0_version)
        if shipped is None:
            return Plan("none", f"waiting: D0's {manifest.package} {manifest.d0_version} is not on PyPI yet")
        if shipped != d0:
            raise Refuse(f"LAUNCH_D0 is {d0.isoformat()} but {manifest.package} {manifest.d0_version} reached PyPI "
                         f"on {shipped.isoformat()} (IST): LAUNCH_D0 must be the day D0 actually shipped")
    window = dt.timedelta(minutes=manifest.window_minutes)
    done_versions: list[str] = []
    for e in manifest.releases:
        slot = e.slot(d0)
        if pretend_unpublished:
            on_pypi = has_release = False
            tag_commit = None
        else:
            on_pypi = world.on_pypi(manifest.package, e.version)
            tag_commit = world.remote_tag_commit(e.tag)
            has_release = world.gh_release_exists(e.tag) if tag_commit else False
        if tag_commit is not None and tag_commit != e.commit:
            raise Refuse(f"tag {e.tag} already exists on {tag_commit[:7]}, not on the manifest's {e.commit[:7]}")
        if on_pypi and tag_commit is None:
            raise Refuse(f"{manifest.package} {e.version} is on PyPI but tag {e.tag} doesn't exist: "
                         "it was published outside the train; a human must look")
        if pretend_unpublished:
            move = e.move_tags
        else:
            # A moving tag is satisfied once it points at this commit or a later one on the same line.
            move = tuple(t for t in e.move_tags if not _tag_at_or_after(world, t, e.commit))
        if on_pypi and has_release and not move:
            done_versions.append(e.version)
            continue  # fully released
        if now < slot:
            return Plan("none", f"next: {manifest.package} {e.version} at {slot.isoformat()}"
                                f" ({', '.join(done_versions) or 'nothing'} already out)")
        started = on_pypi or tag_commit is not None
        if not started and now > slot + window:
            raise Refuse(f"{manifest.package} {e.version} missed its slot {slot.isoformat()} "
                         f"(window {manifest.window_minutes} min); it is never released late without a human")
        if not on_pypi and now > slot + window:
            raise Refuse(f"{manifest.package} {e.version}: tag {e.tag} was pushed but the upload never finished "
                         "inside the window; a human must look")
        # The checks below run for a fresh release and for a resumed one.
        if not world.commit_exists(e.commit):
            raise Refuse(f"commit {e.commit} does not exist in this repository")
        if not world.on_main(e.commit):
            if started:
                raise Refuse(f"{e.tag} exists but {e.commit[:7]} is not on main: a human must look")
            # Merging the release PR is the go. Until then, wait; after the window, the slot is missed.
            return Plan("none", f"waiting: {manifest.package} {e.version} is due but {e.commit[:7]} is not on main yet "
                                f"(merge its PR by {(slot + window).isoformat()})")
        src = world.file_at(e.commit, manifest.version_file)
        if src is None:
            raise Refuse(f"{manifest.version_file} does not exist at {e.commit[:7]}")
        found = read_version(src)
        if found != e.version:
            raise Refuse(f"{manifest.version_file} at {e.commit[:7]} says {found!r}, the manifest says {e.version!r}")
        check_notes(notes_reader(e.notes), e)
        for t in move:
            cur = world.remote_tag_commit(t)
            if cur is not None and not world.is_ancestor(cur, e.commit):
                raise Refuse(f"moving {t} from {cur[:7]} to {e.commit[:7]} would move it sideways or backwards")
        if not pretend_unpublished:
            wait = check_ci(world, e)
            if wait:
                return Plan("none", f"waiting: {wait}")
        return Plan("release", f"{manifest.package} {e.version} is due (slot {slot.isoformat()})", e,
                    need_tag=tag_commit is None, need_pypi=not on_pypi, need_release=not has_release,
                    move_tags=move)
    return Plan("none", f"every release in the manifest is out ({', '.join(done_versions)})")


# ---------------------------------------------------------------- CLI

def _write_outputs(p: Plan, manifest: Manifest | None) -> None:
    out = {
        "action": p.action,
        "reason": p.reason,
        "package": manifest.package if manifest else "",
        "version": p.entry.version if p.entry else "",
        "commit": p.entry.commit if p.entry else "",
        "tag": p.entry.tag if p.entry else "",
        "notes": p.entry.notes if p.entry else "",
        "need_tag": str(p.need_tag).lower(),
        "need_pypi": str(p.need_pypi).lower(),
        "need_release": str(p.need_release).lower(),
        "move_tags": " ".join(p.move_tags),
    }
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            for k, v in out.items():
                f.write(f"{k}={v}\n")
    print(json.dumps(out, indent=2))


def _summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=".github/release-train.json")
    ap.add_argument("--manifest-json", default="", help="inline manifest (dry runs only)")
    ap.add_argument("--d0", default=os.environ.get("LAUNCH_D0", ""))
    ap.add_argument("--now", default="", help="ISO time (dry runs only)")
    ap.add_argument("--hold", default=os.environ.get("RELEASE_TRAIN_HOLD", ""))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pretend-unpublished", action="store_true", help="dry runs only")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    a = ap.parse_args(argv)
    manifest = None
    try:
        if not a.dry_run and (a.now or a.manifest_json or a.pretend_unpublished):
            raise Refuse("--now, --manifest-json and --pretend-unpublished are for dry runs only")
        raw = a.manifest_json or open(a.manifest, encoding="utf-8").read()
        manifest = parse_manifest(raw)
        index = (os.environ.get("PYPI_INDEX") or "pypi").strip()
        if index not in PYPI_BASES:
            raise Refuse(f"PYPI_INDEX must be one of {sorted(PYPI_BASES)}, got {index!r}")
        world = World(a.repo, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"), pypi_base=PYPI_BASES[index])

        def notes_reader(path: str) -> str | None:
            try:
                with open(path, encoding="utf-8") as f:
                    return f.read()
            except FileNotFoundError:
                return None

        p = plan(manifest, parse_d0(a.d0), parse_now(a.now), bool(a.hold.strip()), world, notes_reader,
                 pretend_unpublished=a.pretend_unpublished)
    except Refuse as e:
        msg = f"REFUSED: {e}"
        print(msg, file=sys.stderr)
        _summary(f"### Release train: refused\n\n{msg}")
        return 1
    mode = "DRY RUN: " if a.dry_run else ""
    _summary(f"### Release train\n\n{mode}{p.reason}" + (
        f"\n\nSteps: tag={p.need_tag}, PyPI={p.need_pypi}, GitHub Release={p.need_release}, "
        f"move tags={' '.join(p.move_tags) or 'none'}" if p.action == "release" else ""))
    _write_outputs(p, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
