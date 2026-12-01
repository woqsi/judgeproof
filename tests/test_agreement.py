# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""The agreement report, checked against the MT-Bench reproduction (examples/mt-bench/RESULTS.md)."""
import json

import numpy as np
import pytest

from judgeproof.agreement import kappa, label_order, read_labels, report

from .conftest import FIXTURES


def test_kappa_known_values():
    assert kappa([[50, 0], [0, 50]]) == pytest.approx(1.0)
    assert kappa([[25, 25], [25, 25]]) == pytest.approx(0.0)
    assert np.isnan(kappa([[10, 0], [0, 0]]))  # one label on both sides: undefined


def test_mtbench_binary_matches_published_reproduction():
    rows, skipped = read_labels(FIXTURES / "mtbench_binary.csv")
    assert skipped == 0
    r = report([x[:3] for x in rows], label_order(rows))
    assert r["n_rows"] == 984
    assert r["confusion_rows_human_cols_judge"] == [[470, 62], [62, 390]]
    assert r["agreement"]["value"] == pytest.approx(0.874, abs=5e-4)
    assert r["kappa"]["value"] == pytest.approx(0.746, abs=5e-4)
    lo, hi = r["kappa"]["ci95"]
    assert 0.69 < lo < 0.72 and 0.77 < hi < 0.80   # RESULTS: 0.71 to 0.79
    assert r["always_majority_baseline"]["agreement"] == pytest.approx(0.541, abs=5e-4)


def test_accuracy_trap_rare_label_recall():
    rows, _ = read_labels(FIXTURES / "mtbench_stronger_weaker.csv")
    r = report([x[:3] for x in rows], label_order(rows))
    assert r["agreement"]["value"] == pytest.approx(0.874, abs=5e-4)
    assert r["kappa"]["value"] == pytest.approx(0.35, abs=5e-3)
    assert r["per_label"]["weaker"]["recall"] == pytest.approx(43 / 148)
    assert r["always_majority_baseline"]["agreement"] == pytest.approx(0.85, abs=5e-3)


def test_cli_report_and_group(cli, tmp_path):
    out_json = tmp_path / "r.json"
    code, out, _ = cli("agreement", FIXTURES / "mtbench_binary.csv", "--group", "category", "--json", out_json)
    assert code == 0
    assert "Cohen's kappa: 0.746" in out
    assert "== category = writing ==" in out
    data = json.loads(out_json.read_text())
    assert set(data) >= {"all", "writing", "coding", "gate"}
    assert data["writing"]["kappa"]["value"] == pytest.approx(0.52, abs=5e-3)


def test_cli_gate_passes_and_fails(cli):
    ok, out, _ = cli("agreement", FIXTURES / "mtbench_binary.csv", "--min-kappa", "0.6")
    assert ok == 0 and "OK: all thresholds met" in out
    code, out, _ = cli("agreement", FIXTURES / "mtbench_stronger_weaker.csv", "--min-recall", "weaker=0.5")
    assert code == 1
    assert "recall on 'weaker' is 29.1%" in out
    code, out, _ = cli("agreement", FIXTURES / "mtbench_stronger_weaker.csv", "--min-kappa", "0.6")
    assert code == 1 and "BLOCK" in out


def test_cli_bad_input(cli, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,human\n1,pass\n")
    code, _, err = cli("agreement", bad)
    assert code == 2 and "missing column(s): judge" in err
    code, _, err = cli("agreement", FIXTURES / "mtbench_binary.csv", "--min-recall", "nosuch=0.5")
    assert code == 2 and "not in the data" in err


def test_empty_labels_skipped_and_warnings(cli, tmp_path):
    f = tmp_path / "small.csv"
    f.write_text("id,human,judge\n1,pass,pass\n2,fail,fail\n3,,pass\n4,pass,pass\n")
    code, out, _ = cli("agreement", f)
    assert code == 0
    assert "skipped 1 row(s)" in out
    assert "no disagreements at all" in out
    assert "only 3 labelled rows" in out


def test_repeated_ids_resampled_together():
    rows = [("a", "x", "x"), ("a", "y", "x"), ("b", "y", "y"), ("c", "x", "y")]
    r = report(rows, ["x", "y"])
    assert r["n_rows"] == 4 and r["n_ids"] == 3
