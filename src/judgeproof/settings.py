# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Settings for `input check`: built-in defaults, presets, a settings file
and command-line flags.

Precedence: command-line flag > settings file > preset > built-in default.
The settings file is `--config FILE`, else `judgeproof.toml` in the current
folder, else `[tool.judgeproof]` in `./pyproject.toml`. Input-check settings
sit under an `[input]` table. An unknown key is an error, so a typo can't
pass silently. Every setting and the reason for its default is in
docs/settings.md.
"""
from __future__ import annotations

import difflib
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


def _file_input_table(table: dict, where: str) -> dict:
    if not isinstance(table, dict):
        raise SettingsError(f"{where}: expected a table")
    unknown = [k for k in table if k != "input"]
    if unknown:
        raise SettingsError(f"{where}: unknown setting(s) {unknown}; input-check settings go under an [input] table")
    section = table.get("input", {})
    if not isinstance(section, dict):
        raise SettingsError(f"{where}: [input] must be a table")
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
