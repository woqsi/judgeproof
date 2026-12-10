# Release train

`publish.yml` can release pinned commits on a schedule, so a planned release goes out on its day without anyone at a laptop. Design and review: woqsi/ops#113.

## How a release goes out

1. The release commit is merged to `main` by PR, with green CI. It must be a merge commit, so the gated commit stays in history.
2. `.github/release-train.json` lists the release:
   - `version`;
   - `commit` (full SHA);
   - `day` (days after D0);
   - `not_before` (IST);
   - `notes` (`.github/release-notes/vX.Y.Z.md`, the GitHub Release text);
   - `gate` (the QA gate record for that exact commit);
   - optionally `move_tags: ["v0"]`.
3. From 18:35 to 22:25 IST, every 10 minutes, the workflow plans. When an entry's slot has come, it:
   1. runs `ci.yml` on that exact commit;
   2. builds it and checks the version;
   3. pushes the annotated tag;
   4. uploads to PyPI (Trusted Publishing);
   5. installs it from PyPI in a fresh venv;
   6. publishes the GitHub Release;
   7. moves `v0` if the entry asks.

   It does one release per run. A re-run resumes from the first step not yet done.

## It refuses (red run, nothing released) when

- the commit isn't on `main`, or the source version isn't the manifest's version;
- the tag already exists on another commit;
- CI on the commit is red;
- the notes are missing or still contain draft markers;
- the slot was missed (`window_minutes` after `not_before`). A missed release is never sent late by the schedule;
- `LAUNCH_D0` doesn't match the day the D0 version (`d0_version`) reached PyPI.

## Switches (Settings → Secrets and variables → Actions → Variables)

| Variable | Effect |
|---|---|
| `LAUNCH_D0` = `YYYY-MM-DD` | Arms the train. Unset means nothing is ever released by the schedule. |
| `RELEASE_TRAIN_HOLD` = any text | Pauses the train. To stop a run already going, cancel it in the Actions tab. |
| `PYPI_INDEX` = `testpypi` | Rehearsal repos only: use TestPyPI. |

## Dry runs

Actions → Publish → Run workflow. `dry_run` is ticked by default. A dry run plans, runs CI and builds, but tags, uploads and releases nothing. In dry runs only, you can also set:
- `now` and `d0`, to rehearse a slot;
- `manifest_json`, to try another manifest;
- `pretend_unpublished`, to rehearse a version that's already out.

The planner's tests: `python -m pytest -q .github/scripts`.

## Hand-made releases still work

Publishing a GitHub release by hand builds that tag and uploads it, exactly as before.
