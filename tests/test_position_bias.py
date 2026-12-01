# MIT License. Copyright (c) 2026 Woq. See LICENSE.
import pytest

from judgeproof.position_bias import analyse


def write(tmp_path, rows):
    f = tmp_path / "swaps.csv"
    f.write_text("id,verdict_ab,verdict_ba\n" + "".join(f"{i},{a},{b}\n" for i, a, b in rows))
    return f


def test_consistent_judge():
    rows = [(i, "A", "A") for i in range(50)] + [(i + 50, "B", "B") for i in range(50)]
    r = analyse(rows)
    assert r["flip_rate"]["value"] == 0
    assert r["first_position_rate"]["value"] == pytest.approx(0.5)


def test_judge_that_always_picks_first_shown():
    rows = [(i, "A", "B") for i in range(100)]
    r = analyse(rows)
    assert r["flip_rate"]["value"] == 1
    assert r["full_flips"] == 100
    assert r["first_position_rate"]["value"] == 1


def test_ties_count_as_flips_but_not_as_decided():
    r = analyse([("1", "A", "tie"), ("2", "B", "B")])
    assert r["flip_rate"]["count"] == 1 and r["full_flips"] == 0
    assert r["first_position_rate"]["decided_verdicts"] == 3
    assert r["other_labels"] == ["tie"]


def test_cli_gate(cli, tmp_path):
    rows = [(i, "A", "A") for i in range(84)] + [(i + 84, "A", "B") for i in range(16)]
    f = write(tmp_path, rows)
    code, out, _ = cli("position-bias", f)
    assert code == 0 and "16 of 100 = 16.0%" in out
    code, out, _ = cli("position-bias", f, "--max-flip-rate", "0.1")
    assert code == 1 and "BLOCK" in out
    assert cli("position-bias", f, "--max-flip-rate", "0.2")[0] == 0


def test_custom_labels_and_bad_input(cli, tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("id,first,second\n1,left,right\n2,left,left\n")
    code, out, _ = cli("position-bias", f, "--ab-col", "first", "--ba-col", "second",
                       "--a-label", "left", "--b-label", "right")
    assert code == 0 and "1 of 2" in out
    code, _, err = cli("position-bias", f)
    assert code == 2 and "missing column(s)" in err
