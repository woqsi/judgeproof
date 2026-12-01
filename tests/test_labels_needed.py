# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""labels-needed, checked against finding 5 in examples/mt-bench/RESULTS.md."""
import numpy as np
import pytest

from judgeproof.agreement import InputError, kappa
from judgeproof.labels_needed import binary_cells, estimate

from .conftest import FIXTURES


@pytest.mark.parametrize("k,p,q", [(0.75, 0.46, None), (0.35, 0.15, 0.063), (0.0, 0.3, 0.3), (1.0, 0.2, None)])
def test_binary_cells_have_requested_kappa_and_shares(k, p, q):
    cells = binary_cells(k, p, q)
    assert cells.sum() == pytest.approx(1)
    assert float(kappa(cells * 1000)) == pytest.approx(k, abs=1e-9)
    assert cells[1].sum() == pytest.approx(p)
    assert cells[:, 1].sum() == pytest.approx(p if q is None else q)


def test_impossible_kappa_rejected():
    with pytest.raises(InputError):
        binary_cells(0.9, 0.1, 0.5)


def test_balanced_labels_match_reproduction():
    r = estimate(binary_cells(0.75, 0.46), grid=(100, 200, 400), sims=150, reps=800, seed=1)
    widths = {row["n"]: row["median_width"] for row in r["grid"]}
    assert widths[100] == pytest.approx(0.26, abs=0.02)
    assert widths[200] == pytest.approx(0.19, abs=0.02)
    assert widths[400] == pytest.approx(0.13, abs=0.015)
    assert 150 <= r["labels_needed"] <= 195            # RESULTS: about 172


def test_rare_label_needs_far_more():
    r = estimate(binary_cells(0.35, 0.15, 0.063), grid=(100, 200, 400), sims=150, reps=800, seed=1)
    widths = {row["n"]: row["median_width"] for row in r["grid"]}
    assert widths[100] == pytest.approx(0.52, abs=0.04)
    assert 620 <= r["labels_needed"] <= 800            # RESULTS: about 708


def test_cli_pilot_and_errors(cli):
    code, out, _ = cli("labels-needed", "--pilot", FIXTURES / "mtbench_binary.csv", "--n", "100", "--n", "400",
                       "--sims", "60", "--reps", "400")
    assert code == 0
    assert "pilot" in out and "kappa 0.746" in out
    assert "for a CI width of 0.20" in out
    code, _, err = cli("labels-needed", "--kappa", "0.5")
    assert code == 2 and "--minority" in err


def test_multiclass_pilot(cli, tmp_path):
    rng = np.random.default_rng(0)
    lines = ["id,human,judge"]
    for i in range(300):
        h = rng.choice(["good", "ok", "bad"], p=[0.5, 0.3, 0.2])
        j = h if rng.random() < 0.75 else rng.choice(["good", "ok", "bad"])
        lines.append(f"{i},{h},{j}")
    f = tmp_path / "three.csv"
    f.write_text("\n".join(lines) + "\n")
    code, out, _ = cli("labels-needed", "--pilot", f, "--n", "100", "--n", "200", "--sims", "50", "--reps", "300")
    assert code == 0 and "about" in out
