# `agreement` corpus (0.3.0)

Clean inputs for the 0.3.0 `agreement` contract (woqsi/ops#8). Built by `build.py` from fixed seeds:

```bash
python -m tests.corpus.agreement.build            # rewrite data/*.csv (deterministic)
python -m tests.corpus.agreement.build --golden   # also re-record golden_0.2.0.json; needs judgeproof 0.2.0
```

| File | What it is | Used by |
|---|---|---|
| `scores_1to5.csv` | 600 items, 1-5 scores, a `category` column | criterion 1, compat |
| `scale_1to10.csv` | 1-10 scale where nobody used 4 | numeric positions by value |
| `passfail_messy.csv` | `pass`/`Pass`/`PASS`/`pass ` and `fail`/`Fail`/`FAIL` | criterion 3 |
| `panel_wide.csv`, `panel_long_rater.csv`, `panel_long_norater.csv` | one 3-labeler panel with blanks, three ways | criterion 2, formats |
| `small_plain.csv`, `excel_export.csv` | the same 150 rows; the second with a BOM, CRLF and spaces | `utf-8-sig` |
| `renamed_cols.csv` | `small_plain` with columns `item,gold,model` | compat (`--id-col` etc.) |
| `groups_reserved.csv` | group values `all`, `tool`, `dataset`, `gate`, `writing`; perfect judge only in `all` | criterion 7 |
| `swaps.csv` | pairwise verdicts for `position-bias` | compat, item 6 |

`golden_0.2.0.json` holds what the 0.2.0 release candidate (`sprint1/rc-dryrun` @ f09d2ee) wrote for each
command line in `build.COMMANDS`: exit code and JSON (NaN stored as null). The compatibility tests
(`tests/test_contract_agreement_compat.py`) hold 0.3.0 to it.
