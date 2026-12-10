# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The settings file, presets and precedence (0.2.0)."""
import re

import pytest

from judgeproof.settings import DEFAULTS, SettingsError, resolve

from .conftest import RUN, packets


def test_built_in_defaults(tmp_path):
    s = resolve(cwd=tmp_path)
    assert s.as_dict() == DEFAULTS
    assert s.source == "built-in defaults"


def test_presets(tmp_path):
    strict = resolve(preset="strict", cwd=tmp_path)
    assert strict.pass_levels == ["VERIFIED"] and "text" not in strict.extractors
    lenient = resolve(preset="lenient", cwd=tmp_path)
    assert lenient.pass_levels == ["VERIFIED", "FOUND_IN_TEXT", "CUT"] and lenient.min_result_coverage == 0.5
    assert lenient.passes("CUT", 0.5) and not lenient.passes("CUT", 0.49)
    assert not resolve(cwd=tmp_path).passes("CUT", 0.99)
    # min_result_coverage below 1.0 adds CUT to the effective pass_levels (shown in the report), as in 0.1.x
    loose = resolve(cwd=tmp_path, cli={"min_result_coverage": 0.3})
    assert loose.pass_levels == ["VERIFIED", "FOUND_IN_TEXT", "CUT"]
    assert loose.passes("CUT", 0.3) and not loose.passes("CUT", 0.29)


def test_precedence_flag_over_file_over_preset_over_default(tmp_path):
    (tmp_path / "judgeproof.toml").write_text(
        '[input]\npreset = "lenient"\nmin_result_coverage = 0.7\ncase_sensitive = false\n')
    s = resolve(cwd=tmp_path)
    assert s.preset == "lenient"                       # from the file
    assert s.min_result_coverage == 0.7                # file beats preset (0.5)
    assert s.pass_levels == ["VERIFIED", "FOUND_IN_TEXT", "CUT"]   # preset beats default
    assert s.case_sensitive is False and s.number_tolerance == 0.0
    s = resolve(cwd=tmp_path, cli={"min_result_coverage": 0.9})
    assert s.min_result_coverage == 0.9                # flag beats file
    with pytest.raises(SettingsError, match="can't be used with preset strict"):
        resolve(cwd=tmp_path, preset="strict")   # strict + coverage below 1.0 is a contradiction


def test_coverage_never_a_silent_no_op(tmp_path):
    (tmp_path / "judgeproof.toml").write_text('[input]\npass_levels = ["VERIFIED"]\nmin_result_coverage = 0.5\n')
    with pytest.raises(SettingsError, match="'pass_levels' leaves out CUT but 'min_result_coverage'"):
        resolve(cwd=tmp_path)
    # a flag is a higher layer: it adds CUT
    (tmp_path / "judgeproof.toml").write_text('[input]\npass_levels = ["VERIFIED"]\n')
    assert resolve(cwd=tmp_path, cli={"min_result_coverage": 0.5}).pass_levels == ["VERIFIED", "CUT"]


def test_pyproject_table_and_explicit_config(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n[tool.judgeproof.input]\nnumber_tolerance = 0.5\n')
    s = resolve(cwd=tmp_path)
    assert s.number_tolerance == 0.5 and s.source == "pyproject.toml [tool.judgeproof]"
    other = tmp_path / "ci.toml"
    other.write_text("[input]\nignore_fields = ['timestamp']\n")
    s = resolve(config=str(other), cwd=tmp_path)
    assert s.ignore_fields == ["timestamp"] and s.number_tolerance == 0.0


def test_extractors_and_run_format(tmp_path):
    (tmp_path / "judgeproof.toml").write_text('[input]\npreset = "strict"\nextractors = ["json", "text"]\n'
                                              'run_format = "anthropic_messages"\n')
    s = resolve(cwd=tmp_path)
    assert s.extractors == ["json", "text"] and s.pass_levels == ["VERIFIED"] and s.run_format == "anthropic_messages"
    assert resolve(cwd=tmp_path, cli={"run_format": "openai_chat"}).run_format == "openai_chat"


@pytest.mark.parametrize("body,message", [
    ("[input]\npass_level = ['VERIFIED']\n", "unknown setting 'pass_level'; did you mean 'pass_levels'?"),
    ("[input]\nmin_lone_value = 3\n", "did you mean 'text_min_value_length'?"),
    ("[input]\ntext_fallback = false\n", "did you mean 'extractors'?"),
    ("[input]\nrun_format = 'gemini'\n", "must be one of auto, openai_chat, anthropic_messages"),
    ("[input]\npreset = 'paranoid'\n", "must be one of strict, default, lenient"),
    ("[input]\npass_levels = ['FOUND']\n", "unknown values ['FOUND']"),
    ("[input]\nmin_result_coverage = 2\n", "between 0 and 1"),
    ("[input]\ncase_sensitive = 'no'\n", "true or false"),
    ("[input]\ntext_min_value_length = 2.5\n", "whole number"),
    ("[input]\nredaction_markers = ['']\n", "empty marker"),
    ("[output]\nformat = 'x'\n", "under an [input] table"),
    ("[input\n", "not valid TOML"),
])
def test_bad_settings_are_errors(tmp_path, body, message):
    (tmp_path / "judgeproof.toml").write_text(body)
    with pytest.raises(SettingsError, match=re.escape(message)):
        resolve(cwd=tmp_path)


def test_bad_settings_exit_2(cli, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = packets("inspect-history")[0]
    (tmp_path / "judgeproof.toml").write_text("[input]\ntypo = 1\n")
    code, _, err = cli("input", "check", "--run", RUN, "--packet", p)
    assert code == 2 and "unknown setting 'typo'" in err
    (tmp_path / "judgeproof.toml").unlink()
    code, _, err = cli("input", "check", "--run", RUN, "--packet", p, "--preset", "paranoid")
    assert code == 2 and "--preset" in err
    code, _, err = cli("input", "check", "--run", RUN, "--packet", p, "--config", tmp_path / "nope.toml")
    assert code == 2 and "not found" in err
    code, _, err = cli("input", "check", "--run", RUN, "--packet", p, "--min-result-coverage", "1.5")
    assert code == 2
