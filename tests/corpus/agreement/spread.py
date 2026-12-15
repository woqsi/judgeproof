# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Measure the seed-to-seed spread of every simulated `labels-needed` field (woqsi/ops#98).

    python -m tests.corpus.agreement.spread            # rewrites labels_needed_spread.json

For each golden `labels-needed` command line (with any `--seed` taken out), it runs seeds 1000-1199 and stores
each field's mean, standard deviation, min and max. `tests/qa/mc.py` reads the sd. `exact_on_numpy` is kept from
the existing file: the numpy versions on which the goldens were verified to be bit-exact.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[3]
GOLDEN = ROOT / "tests/corpus/agreement/golden_0.2.0.json"
OUT = ROOT / "tests/corpus/agreement/labels_needed_spread.json"
SEEDS = range(1000, 1200)


def _argv_without_seed(argv):
    argv = list(argv)
    if "--seed" in argv:
        i = argv.index("--seed")
        del argv[i:i + 2]
    return argv


def _one(job):
    argv, seed = job
    sys.path.insert(0, str(ROOT))
    from judgeproof.cli import main
    from tests.qa.mc import simulated_fields
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "o.json"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main([*_argv_without_seed(argv), "--seed", str(seed), "--json", str(p)])
        return " ".join(argv), simulated_fields(json.loads(p.read_text(encoding="utf-8")))


def main() -> None:
    import numpy as np
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["commands"]
    argvs = [c["argv"] for c in golden.values() if c["argv"][0] == "labels-needed"]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_one, [(a, s) for a in argvs for s in SEEDS]))
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    out = {"_about": f"seed-to-seed spread of labels-needed's simulated fields, seeds {SEEDS.start}-{SEEDS.stop - 1}, "
                     f"numpy {np.__version__} (woqsi/ops#98); rebuild with python -m tests.corpus.agreement.spread",
           "exact_on_numpy": old.get("exact_on_numpy", ["2.2.6"]), "commands": {}}
    for argv in argvs:
        k = " ".join(argv)
        vals: dict = {}
        for name, fields in results:
            if name == k:
                for f, v in fields.items():
                    vals.setdefault(f, []).append(v)
        out["commands"][k] = {f: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "min": float(min(v)),
                                  "max": float(max(v))} for f, v in vals.items()}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
