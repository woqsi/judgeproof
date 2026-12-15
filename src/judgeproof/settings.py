# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Settings: built-in defaults, presets (input check only), a settings file
and command-line flags.

Precedence: command-line flag > settings file > preset > built-in default.
The settings file is `--config FILE`, else `judgeproof.toml` in the current
folder, else `[tool.judgeproof]` in `./pyproject.toml`. Settings sit in one
table per command: `[input]` for `input check`, `[labels]` and `[agreement]`
for `agreement`, `[labels_needed]` and `[position_bias]`. Every command
rejects a table name it doesn't know, and checks the keys of the tables it
reads, so a typo can't pass silently. Every setting and the reason for its
default is in docs/settings.md.
"""
from __future__ import annotations

import difflib
import math
import pathlib
import sys
from dataclasses import dataclass

from .events import EXTRACTORS, LEVELS, PARTS

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10 only
    import tomli as tomllib


class SettingsError(ValueError):
    """Bad settings: exit 2."""


DEFAULTS = {
    "preset": "default",
    "require": list(PARTS),
    "pass_levels": ["VERIFIED", "FOUND_IN_TEXT"],
    "min_result_coverage": 1.0,
    "number_tolerance": 0.0,
    "case_sensitive": True,
    "ignore_fields": [],
    "redaction_markers": [],
    "extractors": list(EXTRACTORS),
    "text_min_value_length": 3,
    "run_format": "auto",
}
RUN_FORMATS = ("auto", "openai_chat", "anthropic_messages")
# Keys from earlier drafts, so the error can say what to use instead.
_RENAMED = {"min_lone_value": "text_min_value_length", "text_fallback": "extractors"}

PRESETS = {
    "strict": {"pass_levels": ["VERIFIED"], "extractors": [e for e in EXTRACTORS if e != "text"]},
    "default": {},
    "lenient": {"pass_levels": ["VERIFIED", "FOUND_IN_TEXT", "CUT"], "min_result_coverage": 0.5},
}

_LISTS = {"require": PARTS, "pass_levels": LEVELS, "extractors": EXTRACTORS,
          "ignore_fields": None, "redaction_markers": None}


@dataclass
class Settings:
    preset: str
    require: list
    pass_levels: list
    min_result_coverage: float
    number_tolerance: float
    case_sensitive: bool
    ignore_fields: list
    redaction_markers: list
    extractors: list
    text_min_value_length: int
    run_format: str
    source: str = "built-in defaults"

    def as_dict(self) -> dict:
        return {key: getattr(self, key) for key in DEFAULTS}

    def passes(self, level: str, coverage: float | None) -> bool:
        if level not in self.pass_levels:
            return False
        if level == "CUT":
            return coverage is not None and coverage >= self.min_result_coverage
        return True


def _check_value(key: str, value, where: str):
    """Type- and range-check one setting; return it in its canonical form."""
    def bad(why):
        raise SettingsError(f"{where}: setting '{key}' {why}")

    if key == "preset":
        if not isinstance(value, str) or value not in PRESETS:
            bad(f"must be one of {', '.join(PRESETS)} (got {value!r})")
        return value
    if key in _LISTS:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            bad("must be a list of strings")
        allowed = _LISTS[key]
        if key == "redaction_markers" and any(not v.strip() for v in value):
            bad("must not contain an empty marker (it would match every blank value)")
        if allowed is not None:
            unknown = [v for v in value if v not in allowed]
            if unknown:
                bad(f"has unknown values {unknown} (choose from {', '.join(allowed)})")
        return list(value)
    if key == "run_format":
        if not isinstance(value, str) or value not in RUN_FORMATS:
            bad(f"must be one of {', '.join(RUN_FORMATS)} (got {value!r})")
        return value
    if key == "case_sensitive":
        if not isinstance(value, bool):
            bad("must be true or false")
        return value
    if key in ("min_result_coverage", "number_tolerance"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            bad("must be a number")
        if value < 0 or (key == "min_result_coverage" and value > 1):
            bad("must be between 0 and 1" if key == "min_result_coverage" else "must not be negative")
        return float(value)
    if key == "text_min_value_length":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            bad("must be a whole number, 0 or more")
        return value
    bad("is not a known setting")  # pragma: no cover


def _suggest(key: str) -> str:
    if key in _RENAMED:
        return f"; did you mean '{_RENAMED[key]}'?"
    close = difflib.get_close_matches(key, list(DEFAULTS), n=1, cutoff=0.5)
    if close:
        return f"; did you mean '{close[0]}'?"
    return f" (known settings: {', '.join(DEFAULTS)})"


def _check_layer(table: dict, where: str) -> dict:
    out = {}
    for key, value in table.items():
        if key not in DEFAULTS:
            raise SettingsError(f"{where}: unknown setting '{key}'{_suggest(key)}")
        out[key] = _check_value(key, value, where)
    return out


def _read_toml(path: pathlib.Path) -> dict:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except OSError as exc:
        raise SettingsError(f"cannot read settings file {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError(f"{path}: not valid TOML: {exc}") from exc


def find_file(config: str | None, cwd: pathlib.Path | None = None) -> tuple[dict, str] | None:
    """The judgeproof settings table and where it came from, or None."""
    cwd = cwd or pathlib.Path.cwd()
    if config:
        path = pathlib.Path(config)
        if not path.is_file():
            raise SettingsError(f"settings file not found: {config}")
        data = _read_toml(path)
        if path.name == "pyproject.toml":
            return data.get("tool", {}).get("judgeproof", {}), f"{path} [tool.judgeproof]"
        return data, str(path)
    path = cwd / "judgeproof.toml"
    if path.is_file():
        return _read_toml(path), "judgeproof.toml"
    path = cwd / "pyproject.toml"
    if path.is_file():
        data = _read_toml(path)
        table = data.get("tool", {}).get("judgeproof")
        if table is not None:
            return table, "pyproject.toml [tool.judgeproof]"
    return None


TABLES = ("input", "labels", "agreement", "labels_needed", "position_bias")


def file_tables(table: dict, where: str) -> dict:
    """Check the table names of a settings file (not their keys)."""
    if not isinstance(table, dict):
        raise SettingsError(f"{where}: expected a table")
    loose = [k for k, v in table.items() if not isinstance(v, dict)]
    if loose:
        raise SettingsError(f"{where}: unknown setting(s) {loose}; settings go under a table such as "
                            "[agreement], and input-check settings go under an [input] table")
    unknown = [k for k in table if k not in TABLES]
    if unknown:
        close = difflib.get_close_matches(unknown[0], TABLES, n=1, cutoff=0.6)
        hint = f"; did you mean [{close[0]}]?" if close else ""
        raise SettingsError(f"{where}: unknown table(s) {unknown}{hint} (known tables: "
                            f"{', '.join(f'[{t}]' for t in TABLES)}; input-check settings go under an [input] table)")
    return table


def _file_input_table(table: dict, where: str) -> dict:
    section = file_tables(table, where).get("input", {})
    return _check_layer(section, f"{where} [input]")


def _apply(current: dict, layer: dict, name: str, origin: dict) -> None:
    for key, value in layer.items():
        if key != "preset":
            current[key] = value
            origin[key] = name


def resolve(config: str | None = None, preset: str | None = None, cli: dict | None = None,
            cwd: pathlib.Path | None = None) -> Settings:
    """Settings in effect. `cli` holds flags the user actually gave."""
    found = find_file(config, cwd)
    file_layer, where = ({}, None)
    if found is not None:
        file_layer = _file_input_table(found[0], found[1])
        where = found[1]
    if preset is not None:
        name = _check_value("preset", preset, "--preset")
    else:
        name = file_layer.get("preset", DEFAULTS["preset"])

    current = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
    origin: dict = {}
    _apply(current, PRESETS[name], f"preset {name}", origin)
    _apply(current, file_layer, where or "settings file", origin)
    _apply(current, _check_layer(cli or {}, "command line"), "command line", origin)
    current["preset"] = name
    # min_result_coverage below 1.0 means "a cut result this complete passes",
    # so CUT joins the passing levels, and the report shows it.
    if current["min_result_coverage"] < 1.0 and "CUT" not in current["pass_levels"]:
        if name == "strict":
            raise SettingsError(f"min_result_coverage {current['min_result_coverage']:g} (from "
                                f"{origin['min_result_coverage']}) can't be used with preset strict, which passes "
                                "VERIFIED only; remove min_result_coverage or use preset default or lenient")
        if origin.get("pass_levels") == origin["min_result_coverage"]:
            raise SettingsError(f"{origin['pass_levels']}: 'pass_levels' leaves out CUT but 'min_result_coverage' is "
                                f"{current['min_result_coverage']:g}, so the coverage setting would do nothing; "
                                "add \"CUT\" to pass_levels or remove min_result_coverage")
        current["pass_levels"] = current["pass_levels"] + ["CUT"]
    current["extractors"] = [e for e in EXTRACTORS if e in current["extractors"]]
    return Settings(**current, source=where or "built-in defaults")


# ---------------------------------------------------------------------------
# Tables for `agreement` (and, later, `labels-needed` and `position-bias`).
# Each key: (default, checker). A checker gets (value, name) and returns the
# value in canonical form or raises SettingsError. `name` is how the message
# refers to the setting ("[agreement] reps" or "--reps").

def _fail(name, why):
    raise SettingsError(f"{name} {why}")


def _is_num(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def str_value(v, name):
    if not isinstance(v, str) or not v.strip():
        _fail(name, "must be a non-empty string")
    return v


def opt_str(v, name):
    return None if v is None else str_value(v, name)


def str_list(v, name):
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        _fail(name, "must be a list of strings")
    return list(v)


def nonempty_str_list(v, name):
    v = str_list(v, name)
    if not v or any(not x.strip() for x in v):
        _fail(name, "must be a non-empty list of non-empty strings")
    return v


def opt_label_list(v, name):
    if v is None:
        return None
    v = str_list(v, name)
    if any(not x.strip() for x in v):
        _fail(name, "must not contain an empty label")
    return v


def boolean(v, name):
    if not isinstance(v, bool):
        _fail(name, "must be true or false")
    return v


def choice(*options):
    def check(v, name):
        if not isinstance(v, str) or v not in options:
            _fail(name, f"must be one of {', '.join(options)} (got {v!r})")
        return v
    return check


def number(lo=None, hi=None, optional=True):
    def check(v, name):
        if v is None and optional:
            return None
        if not _is_num(v):
            _fail(name, "must be a number")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            rng = (f"between {lo:g} and {hi:g}" if lo is not None and hi is not None
                   else f"{lo:g} or more" if lo is not None else f"{hi:g} or less")
            _fail(name, f"must be {rng} (got {v!r})")
        return float(v)
    return check


def whole(lo, optional=False):
    def check(v, name):
        if v is None and optional:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            _fail(name, f"must be a whole number, {lo} or more (got {v!r})")
        return v
    return check


def confidence(v, name):
    if not _is_num(v):
        _fail(name, "must be a number")
    if 1 < v < 100:
        _fail(name, f"must be between 0.5 and 1, as a share: write {v / 100:g}, not {v!r}")
    if not 0.5 < v < 1:
        _fail(name, f"must be between 0.5 and 1, not included (got {v!r})")
    return float(v)


def label_table(lo, hi):
    def check(v, name):
        if not isinstance(v, dict):
            _fail(name, "must be a table of label = number, e.g. {fail = 0.8}")
        out = {}
        for label, value in v.items():
            if not label.strip():
                _fail(name, "has an empty label")
            out[label] = number(lo, hi, optional=False)(value, f"{name}.{label}")
        return out
    return check


def aliases(v, name):
    if not isinstance(v, dict):
        _fail(name, 'must be a table of canonical label = ["spelling", ...]')
    out = {}
    for canon, spellings in v.items():
        if not canon.strip():
            _fail(name, "has an empty canonical label")
        if isinstance(spellings, str):
            spellings = [spellings]
        out[canon] = str_list(spellings, f"{name}.{canon}")
    return out


LABELS_KEYS = {
    "id_col": ("id", str_value),
    "human_cols": (["human"], nonempty_str_list),
    "judge_col": ("judge", str_value),
    "rater_col": (None, opt_str),
    "case_sensitive": (True, boolean),
    "aliases": ({}, aliases),
    "label_order": (None, opt_label_list),
    "missing_values": ([], str_list),
}
AGREEMENT_KEYS = {
    "confidence": (0.95, confidence),
    "reps": (2000, whole(1)),
    "seed": (0, whole(0)),
    "weights": ("none", choice("none", "linear", "quadratic")),
    "min_kappa": (None, number(-1, 1)),
    "min_weighted_kappa": (None, number(-1, 1)),
    "min_recall": ({}, label_table(0, 1)),
    "min_precision": ({}, label_table(0, 1)),
    "min_items": (None, whole(1, optional=True)),
    "within_humans": (None, number(0)),
    "gate_basis": ("point", choice("point", "lower")),
    "baseline": (None, opt_str),
    "max_kappa_drop": (None, number(0)),
    "max_recall_drop": (None, number(0)),
    "baseline_data": ("same", choice("same", "any")),
}


def open_range(lo, hi):
    def check(v, name):
        if v is None:
            return None
        if not _is_num(v):
            _fail(name, "must be a number")
        if not lo < v < hi:
            _fail(name, f"must be between {lo:g} and {hi:g}, not included (got {v!r})")
        return float(v)
    return check


def whole_list(lo):
    def check(v, name):
        if not isinstance(v, list) or not v or any(isinstance(x, bool) or not isinstance(x, int) or x < lo for x in v):
            _fail(name, f"must be a non-empty list of whole numbers, {lo} or more")
        return sorted(set(v))
    return check


LABELS_NEEDED_KEYS = {
    "pilot": (None, opt_str),
    "kappa": (None, number(-1, 1)),
    "minority": (None, open_range(0, 1)),
    "judge_minority": (None, open_range(0, 1)),
    "width": (0.2, open_range(0, 2)),
    "n": ([25, 50, 100, 200, 400, 800, 1600], whole_list(2)),
    "sims": (200, whole(1)),
    "reps": (1000, whole(1)),
    "seed": (0, whole(0)),
}
POSITION_BIAS_KEYS = {
    "id_col": ("id", str_value),
    "ab_col": ("verdict_ab", str_value),
    "ba_col": ("verdict_ba", str_value),
    "a_label": ("A", str_value),
    "b_label": ("B", str_value),
    "reps": (2000, whole(1)),
    "seed": (0, whole(0)),
    "max_flip_rate": (None, number(0, 1)),
}
SPECS = {"labels": LABELS_KEYS, "agreement": AGREEMENT_KEYS, "labels_needed": LABELS_NEEDED_KEYS,
         "position_bias": POSITION_BIAS_KEYS}


def layered(table: str, file_tables: dict, where: str | None, flags: dict) -> tuple[dict, dict]:
    """flag > file > built-in default for one table. `flags` maps a key to
    (value or None, flag name)."""
    out, origin = {}, {}
    for key, (default, check) in SPECS[table].items():
        out[key], origin[key] = default, "default"
        if key in file_tables.get(table, {}):
            out[key], origin[key] = file_tables[table][key], f"{where} [{table}]"
        value, flag = flags.get(key, (None, None))
        if value is not None:
            out[key], origin[key] = check(value, flag), flag
    return out, origin


def check_table(table, keys: dict, name: str) -> dict:
    """Type- and range-check the keys of one file table."""
    if not isinstance(table, dict):
        raise SettingsError(f"{name} must be a table")
    out = {}
    for key, value in table.items():
        if key == "preset":
            raise SettingsError(f"{name}: 'preset' is not a setting here; presets apply to `input check` only")
        if key not in keys:
            close = difflib.get_close_matches(key, list(keys), n=1, cutoff=0.5)
            hint = f"; did you mean '{close[0]}'?" if close else f" (known settings: {', '.join(keys)})"
            raise SettingsError(f"{name}: unknown setting '{key}'{hint}")
        out[key] = keys[key][1](value, f"{name} {key}")
    return out


def load_tables(names, config: str | None = None, cwd: pathlib.Path | None = None) -> tuple[dict, str | None]:
    """The file tables `names` (checked against their key lists), and where they came from."""
    found = find_file(config, cwd)
    if found is None:
        return {name: {} for name in names}, None
    data, where = found
    file_tables(data, where)
    return {name: check_table(data.get(name, {}), SPECS[name], f"{where} [{name}]") for name in names}, where
