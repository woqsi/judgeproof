# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Reading human and judge labels for `agreement`: the three CSV shapes,
label matching (case, aliases, missing values) and the checks on them.

An *item* is a distinct id. It has a judge label and zero or more human
labels. Every (item, human label) is one judge-vs-human pair, as in 0.2.0.

Shapes:
  single  one human column; ids are unique
  wide    several human columns, one per labeler; a blank cell = not labeled
  long    one row per (item, labeler); the id repeats. `rater_col` names the
          labeler and turns duplicate (id, rater) rows into an error.

Label matching, for every label in every column (and every label a setting
names): strip outer whitespace; case-fold if case_sensitive is false; treat
the spellings in `missing_values` as blank; then look the result up in the
alias table. Labels are never merged any other way: look-alike labels only
warn.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

NUMERIC = re.compile(r"-?[0-9]+(\.[0-9]+)?")
MISSING_LIKE = {"nan", "none", "null", "n/a", "na"}


class InputError(Exception):
    """Bad input: exit 2."""


def is_numeric(label: str) -> bool:
    """Finite ASCII decimals only: no exponent, nan, inf, underscores or non-ASCII digits."""
    return NUMERIC.fullmatch(label) is not None


class LabelMatcher:
    """Turns a raw cell into an internal key (or None for missing)."""

    def __init__(self, case_sensitive=True, aliases=None, missing_values=()):
        self.case_sensitive = case_sensitive
        self.missing = {self._fold(m) for m in missing_values if m.strip()}
        self.lookup = {}          # folded spelling -> canonical key
        self.canonical = {}       # canonical key -> canonical as written
        owner = {}
        for canon in aliases or {}:
            ckey = self._fold(canon)
            if not ckey:
                raise InputError("aliases: a canonical label is empty")
            if ckey in self.canonical:
                how = "the same label" if case_sensitive else "the same label once case is ignored"
                raise InputError(f"aliases: '{self.canonical[ckey]}' and '{canon}' are {how}; list it once")
            self.canonical[ckey] = canon.strip()
        for canon, spellings in (aliases or {}).items():
            ckey = self._fold(canon)
            for sp in [canon, *spellings]:
                key = self._fold(sp)
                if not key:
                    raise InputError(f"aliases: '{canon}' lists an empty spelling")
                if key in self.canonical and key != ckey:
                    raise InputError(f"aliases: '{sp.strip()}' is listed under '{canon}' but is itself a canonical "
                                     "label; list each spelling under one canonical label")
                if key in owner and owner[key] != ckey:
                    raise InputError(f"aliases: '{sp.strip()}' is listed under both '{self.canonical[owner[key]]}' "
                                     f"and '{canon}'")
                if key in self.missing:
                    raise InputError(f"'{sp.strip()}' is both in missing_values and an alias of '{canon}'")
                owner[key] = ckey
                self.lookup[key] = ckey

    def _fold(self, raw: str) -> str:
        s = raw.strip()
        return s if self.case_sensitive else s.casefold()

    def key(self, raw) -> str | None:
        s = (raw or "").strip()
        if not s:
            return None
        f = s if self.case_sensitive else s.casefold()
        if f in self.missing:
            return None
        return self.lookup.get(f, f)


@dataclass
class Dataset:
    format: str
    human_cols: list
    rater_col: str | None
    pairs: list                    # (id, human, judge, group) with display labels
    n_rows_read: int
    skipped: dict
    fingerprint: str
    n_items: int
    n_items_multi: int
    judge_conflicts: list          # ids whose rows give different judge labels
    judge_blank: list              # sorted [id, rater or column] pairs with a human label but no judge label
    multi_row_ids: int             # ids with several rows (long format)
    warnings: list = field(default_factory=list)
    display: dict = field(default_factory=dict)   # key -> display label
    matcher: LabelMatcher | None = None

    def resolve(self, raw: str, what: str) -> str:
        """A label named in a setting, matched the same way as the data."""
        key = self.matcher.key(raw)
        if key is None:
            raise InputError(f"{what}: label {raw!r} is blank or a missing value")
        return self.display.get(key, self.matcher.canonical.get(key, raw.strip()))


def fingerprint(human_by_id: dict) -> str:
    """SHA-256 of one canonical JSON line per item: [id, sorted human labels]."""
    lines = [json.dumps([i, sorted(labs)], ensure_ascii=False, separators=(",", ":"))
             for i, labs in sorted(human_by_id.items()) if labs]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _pick(counter: Counter) -> str:
    """Most frequent spelling; ties to the first in plain code-point order."""
    return min(counter, key=lambda s: (-counter[s], s))


def read(path, *, id_col="id", human_cols=("human",), judge_col="judge", rater_col=None, group=None,
         matcher: LabelMatcher | None = None) -> Dataset:
    matcher = matcher or LabelMatcher()
    human_cols = list(human_cols)
    if len(set(human_cols)) != len(human_cols):
        raise InputError(f"a human column is listed twice: {human_cols}")
    if judge_col in human_cols:
        raise InputError(f"'{judge_col}' is both the judge column and a human column")
    wide = len(human_cols) > 1
    if wide and rater_col:
        raise InputError("--rater-col is for long format (one human column, one row per labeler); "
                         "with several human columns each column is a labeler")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        need = {id_col, judge_col, *human_cols} | ({group} if group else set()) | ({rater_col} if rater_col else set())
        missing = need - set(reader.fieldnames or [])
        if missing:
            hint = ""
            if set(human_cols) & missing and len(human_cols) == 1:
                hint = ("; for several labelers, pass --human-col once per labeler column (or human_cols in "
                        "[labels])")
            raise InputError(f"missing column(s): {', '.join(sorted(missing))}{hint}")
        raw_rows = list(reader)

    human_spell, judge_spell = defaultdict(Counter), defaultdict(Counter)
    rows = []                      # (id, [human keys], judge key, group, rater, [labeler per human key])
    rows_per_id = Counter()
    blank_ids = 0
    for r in raw_rows:
        i = r[id_col] if r[id_col] is not None else ""
        if not i.strip():
            blank_ids += 1
        rows_per_id[i] += 1
        hs, who = [], []
        rater = (r[rater_col] or "").strip() if rater_col else None
        for col in human_cols:
            k = matcher.key(r[col])
            if k is not None:
                hs.append(k)
                who.append(rater if rater_col else col)
                human_spell[k][(r[col] or "").strip()] += 1
        j = matcher.key(r[judge_col])
        if j is not None:
            judge_spell[j][(r[judge_col] or "").strip()] += 1
        rows.append((i, hs, j, r[group] if group else None, rater, who))
    if blank_ids:
        raise InputError(f"{blank_ids} row(s) have an empty id; every row needs an id (rows with an empty id would "
                         "all count as one item)")

    id_twins = _groups(sorted(rows_per_id), _loose)
    repeated = [i for i, c in rows_per_id.items() if c > 1]
    fmt = "wide" if wide else ("long" if (rater_col or repeated) else "single")
    warnings = []
    if wide and repeated:
        raise InputError(f"{len(repeated)} id(s) repeat (e.g. {sorted(repeated)[0]!r}), but several human columns "
                         "mean one row per item; use one human column and --rater-col for long format")
    if rater_col:
        seen = set()
        for n, (i, _, _, _, rater, _) in enumerate(rows, start=2):
            if not rater:
                raise InputError(f"row {n}: the rater column '{rater_col}' is blank")
            if (i, rater) in seen:
                raise InputError(f"id {i!r} has two rows for rater {rater!r} (row {n}); each labeler labels an item once")
            seen.add((i, rater))
    elif repeated:
        warnings.append(f"{len(repeated)} ids have several rows; pass --rater-col to check for duplicates")
    if id_twins:
        warnings.append(f"{len(id_twins)} group(s) of ids differ only by spaces, Unicode form or invisible characters "
                        f"(e.g. {_names(id_twins[0])}); they count as different items")

    # Display spelling: canonical alias name as written; else, when case is
    # ignored, the most frequent human spelling (judge spelling if no human
    # used it); else the label itself.
    display = {}
    for k in set(human_spell) | set(judge_spell):
        if k in matcher.canonical:
            display[k] = matcher.canonical[k]
        elif matcher.case_sensitive:
            display[k] = k
        else:
            display[k] = _pick(human_spell[k] if human_spell[k] else judge_spell[k])

    pairs, skipped = [], {"no_judge_label": 0, "no_human_label": 0}
    human_by_id, judges_by_id, analysed = defaultdict(list), defaultdict(set), set()
    judge_blank = []               # [id, labeler] for each human label the judge left blank
    for i, hs, j, g, _, who in rows:
        human_by_id[i].extend(display[h] for h in hs)
        if j is None:
            skipped["no_judge_label"] += 1
            judge_blank.extend([i, w] for w in who)
            continue
        if not hs:
            skipped["no_human_label"] += 1
            continue
        analysed.add(i)
        judges_by_id[i].add(display[j])
        pairs.extend((i, display[h], display[j], g) for h in hs)
    if not pairs:
        raise InputError("no rows with both a human and a judge label")

    conflicts = sorted(i for i, js in judges_by_id.items() if len(js) > 1)
    if conflicts:
        warnings.append(f"{len(conflicts)} id(s) have different judge labels on different rows "
                        f"(e.g. {conflicts[0]!r}); the human baseline needs one judge label per item")
    per_item = Counter(p[0] for p in pairs)
    ds = Dataset(
        format=fmt, human_cols=human_cols, rater_col=rater_col, pairs=pairs, n_rows_read=len(raw_rows),
        skipped=skipped, fingerprint=fingerprint(human_by_id), n_items=len(analysed),
        n_items_multi=sum(1 for c in per_item.values() if c > 1), judge_conflicts=conflicts,
        multi_row_ids=len(repeated), judge_blank=sorted(judge_blank), warnings=warnings, display=display, matcher=matcher)
    ds.warnings.extend(look_alikes(sorted(set(display.values())), matcher))
    return ds


def _loose(label: str) -> str:
    s = "".join(ch for ch in unicodedata.normalize("NFKC", label) if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", s).strip()


def look_alikes(labels: list, matcher: LabelMatcher) -> list:
    """Warnings for labels that look the same but are kept apart."""
    out = []
    if matcher.case_sensitive:
        for group in _groups(labels, str.casefold):
            out.append(f"labels {_names(group)} differ only by case: set case_sensitive = false "
                       "(or --ignore-case), or add an alias, if they mean the same")
    key = (lambda s: _loose(s)) if matcher.case_sensitive else (lambda s: _loose(s).casefold())
    for group in _groups(labels, key):
        if matcher.case_sensitive and len({s.casefold() for s in group}) == 1:
            continue   # already reported as a case difference
        out.append(f"labels {_names(group)} differ only by spaces inside the label, Unicode form or invisible "
                   "characters: add an alias if they mean the same")
    for lab in labels:
        cf = [f"U+{ord(ch):04X}" for ch in lab if unicodedata.category(ch) == "Cf"]
        if cf:
            out.append(f"label {lab!r} contains an invisible character ({', '.join(sorted(set(cf)))})")
    for group in _groups([lab for lab in labels if is_numeric(lab)], float):
        out.append(f"labels {_names(group)} are the same number: add an alias if they mean the same")
    for lab in labels:
        if lab.casefold() in MISSING_LIKE:
            out.append(f"label {lab!r} looks like a missing-value marker; if it means 'no label', "
                       "add it to missing_values")
    return out


def numeric_twins(labels) -> list:
    """Groups of numeric labels with the same value (4 and 4.0)."""
    return _groups([lab for lab in labels if is_numeric(lab)], float)


def _groups(labels, key) -> list:
    buckets = defaultdict(list)
    for lab in labels:
        buckets[key(lab)].append(lab)
    return [sorted(g) for g in buckets.values() if len(g) > 1]


def _names(group) -> str:
    return " and ".join(repr(g) for g in group)
