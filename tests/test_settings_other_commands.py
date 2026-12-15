# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Item 6 (0.3.0): labels-needed and position-bias read the settings file."""
import json

import pytest

from .conftest import FIXTURES

FAST = ["--n", "100", "--n", "200", "--sims", "30", "--reps", "300"]


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def toml(tmp_path, text, name="judgeproof.toml"):
    (tmp_path / name).write_text(text)


def swaps(tmp_path, flips=20, n=100):
    rows = ["id,verdict_ab,verdict_ba"] + [f"q{i},A,{'B' if i < flips else 'A'}" for i in range(n)]
    f = tmp_path / "pb.csv"
    f.write_text("\n".join(rows) + "\n")
    return f


def test_position_bias_gate_from_file_and_flag_override(cli, tmp_path):
    f = swaps(tmp_path)
    toml(tmp_path, "[position_bias]\nmax_flip_rate = 0.1\n")
    code, out, _ = cli("position-bias", f)
    assert code == 1 and "above --max-flip-rate 10.0%" in out and "settings: judgeproof.toml" in out
    assert cli("position-bias", f, "--max-flip-rate", "0.3")[0] == 0


def test_position_bias_columns_and_labels_from_file(cli, tmp_path):
    f = tmp_path / "pb.csv"
    f.write_text("item,first,second\n1,left,right\n2,left,left\n")
    toml(tmp_path, '[tool.judgeproof.position_bias]\nid_col = "item"\nab_col = "first"\nba_col = "second"\n'
                   'a_label = "left"\nb_label = "right"\n', "pyproject.toml")
    code, out, _ = cli("position-bias", f)
    assert code == 0 and "left <-> right outright: 1" in out


@pytest.mark.parametrize("body,message", [
    ("[position_bias]\nmax_flip = 0.1\n", "did you mean 'max_flip_rate'"),
    ("[position_bias]\nmax_flip_rate = 10\n", "between 0 and 1"),
    ("[position_bias]\nseed = -1\n", "0 or more"),
    ("[position_bias]\npreset = 'strict'\n", "presets apply to `input check` only"),
])
def test_position_bias_bad_settings_exit_2(cli, tmp_path, body, message):
    f = swaps(tmp_path)
    toml(tmp_path, body)
    code, _, err = cli("position-bias", f)
    assert code == 2 and message in err


def test_position_bias_ignores_other_tables_keys(cli, tmp_path):
    f = swaps(tmp_path)
    toml(tmp_path, "[agreement]\nmin_kapa = 1\n[labels_needed]\nwidht = 1\n")
    assert cli("position-bias", f)[0] == 0
    toml(tmp_path, "[positon_bias]\n")
    code, _, err = cli("position-bias", f)
    assert code == 2 and "did you mean [position_bias]" in err


def test_position_bias_seed_and_reps_from_file_change_the_result(cli, tmp_path):
    f = swaps(tmp_path)
    cli("position-bias", f, "--json", tmp_path / "a.json")
    toml(tmp_path, "[position_bias]\nseed = 5\nreps = 500\n")
    cli("position-bias", f, "--json", tmp_path / "b.json")
    a, b = (json.loads((tmp_path / n).read_text()) for n in ("a.json", "b.json"))
    assert a["flip_rate"]["value"] == b["flip_rate"]["value"] and a["flip_rate"]["ci95"] != b["flip_rate"]["ci95"]


def test_labels_needed_from_file(cli, tmp_path):
    toml(tmp_path, "[labels_needed]\nkappa = 0.75\nminority = 0.46\nwidth = 0.3\nn = [100, 200]\nsims = 30\nreps = 300\n")
    code, out, _ = cli("labels-needed")
    assert code == 0 and "for a CI width of 0.30" in out and "(30 simulated label sets per row, 300" in out
    code, out, _ = cli("labels-needed", "--width", "0.2")
    assert code == 0 and "for a CI width of 0.20" in out


def test_labels_needed_pilot_and_label_settings_from_file(cli, tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("id,a,b,judge\n" + "".join(f"{i},{'Pass' if i % 3 else 'fail'},{'pass' if i % 3 else 'Fail'},"
                                            f"{'pass' if i % 4 else 'fail'}\n" for i in range(120)))
    toml(tmp_path, f'[labels]\nhuman_cols = ["a", "b"]\ncase_sensitive = false\n[labels_needed]\npilot = "{f.name}"\n')
    code, out, _ = cli("labels-needed", *FAST)
    assert code == 0 and "240 labels" in out
    assert "human label shares" in out and out.count("%") >= 2
    code, out, _ = cli("labels-needed", *FAST, "--no-ignore-case")
    assert code == 0 and "differ only by case" in out


@pytest.mark.parametrize("body,message", [
    ("[labels_needed]\nwidht = 0.2\n", "did you mean 'width'"),
    ("[labels_needed]\nwidth = 2\n", "between 0 and 2"),
    ("[labels_needed]\nn = [100, 1]\n", "whole numbers, 2 or more"),
    ("[labels_needed]\nsims = 0\n", "1 or more"),
    ("[labels]\nhuman_col = 'x'\n", "did you mean 'human_cols'"),
])
def test_labels_needed_bad_settings_exit_2(cli, tmp_path, body, message):
    toml(tmp_path, body)
    code, _, err = cli("labels-needed", "--kappa", "0.5", "--minority", "0.3")
    assert code == 2 and message in err


def test_labels_needed_flags_are_checked(cli):
    code, _, err = cli("labels-needed", "--kappa", "0.5", "--minority", "0.3", "--seed", "-1")
    assert code == 2 and "0 or more" in err
    code, _, err = cli("labels-needed", "--kappa", "0.5", "--minority", "1.5")
    assert code == 2 and "between 0 and 1" in err


def test_labels_needed_pilot_matches_0_2_0(cli):
    code, out, _ = cli("labels-needed", "--pilot", FIXTURES / "mtbench_binary.csv", *FAST)
    assert code == 0 and "984 labels, kappa 0.746" in out
