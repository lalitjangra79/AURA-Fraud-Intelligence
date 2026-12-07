# Data quality reports

This directory holds the reports generated from the **real** dataset by:

```bash
python scripts/generate_reports.py
```

which writes:

| File | Purpose |
| --- | --- |
| `data/processed/manifest.json` | Dataset fingerprint: SHA-256, size, shape, dtypes, missing/duplicate counts, class balance, `Time` range, UTC timestamp |
| `docs/reports/data_quality_report.json` | Machine-readable validation results and column profile |
| `docs/reports/data_quality_report.md` | Human-readable report with the pass/fail verdict |

**Current status: not generated.** `data/raw/creditcard.csv` is not present in this workspace, so
no report exists yet. Nothing in this directory may be hand-written or filled with estimated
numbers — every value must come from a real run over the real file.

Once the dataset is in place, commit the generated `data_quality_report.{json,md}` so reviewers
can see the validation result without downloading the data; the manifest stays untracked because
`data/processed/` is git-ignored.

The checks themselves are unit-tested against small synthetic fixtures in
`tests/unit/test_ingestion_*.py`, and `tests/integration/test_real_dataset_contract.py` runs the
full contract against the real CSV when it is available (it skips cleanly when it is not).
