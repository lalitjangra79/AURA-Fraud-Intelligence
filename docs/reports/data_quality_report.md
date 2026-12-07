# AURA — Data Quality Report

*Generated at 2026-12-06T11:05:12.183219+00:00 from `creditcard.csv`.*

Every value below is computed from the file named above; nothing is estimated.

## Verdict

**PASS — no blocking findings** — 0 error(s), 1 warning(s).

## Dataset

| Property | Value |
| --- | --- |
| Dataset | ULB Credit Card Fraud Detection |
| File | `creditcard.csv` |
| SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| File size | 150,828,752 bytes |
| Rows | 284,807 |
| Columns | 31 |
| Schema version | 1 |

## Findings

| Severity | Code | Count | Columns | Message |
| --- | --- | ---: | --- | --- |
| warning | `duplicate_rows` | 1081 | — | 1081 fully duplicated row(s) detected. They are reported and preserved; raw data is never modified. |

## Class distribution

| Class | Rows | Share |
| --- | ---: | ---: |
| 1 — fraud | 492 | 0.173% |
| 0 — legitimate | 284,315 | 99.827% |

## Amount and time

| Metric | Value |
| --- | --- |
| Amount min | 0.0 |
| Amount max | 25691.16 |
| Amount mean | 88.34961925093134 |
| Amount median | 22.0 |
| Zero-amount rows | 1,825 |
| Time min (s) | 0.0 |
| Time max (s) | 172792.0 |
| Time span (hours) | 47.99777777777778 |

## Duplicates and missing values

- Duplicate rows: **1,081** (reported and preserved; raw data is never modified).
- Missing cells: **0**.

## Columns

| Column | dtype | Distinct | Missing |
| --- | --- | ---: | ---: |
| Time | `float64` | 124,592 | 0 |
| V1 | `float64` | 275,663 | 0 |
| V2 | `float64` | 275,663 | 0 |
| V3 | `float64` | 275,663 | 0 |
| V4 | `float64` | 275,663 | 0 |
| V5 | `float64` | 275,663 | 0 |
| V6 | `float64` | 275,663 | 0 |
| V7 | `float64` | 275,663 | 0 |
| V8 | `float64` | 275,663 | 0 |
| V9 | `float64` | 275,663 | 0 |
| V10 | `float64` | 275,663 | 0 |
| V11 | `float64` | 275,663 | 0 |
| V12 | `float64` | 275,663 | 0 |
| V13 | `float64` | 275,663 | 0 |
| V14 | `float64` | 275,663 | 0 |
| V15 | `float64` | 275,663 | 0 |
| V16 | `float64` | 275,663 | 0 |
| V17 | `float64` | 275,663 | 0 |
| V18 | `float64` | 275,663 | 0 |
| V19 | `float64` | 275,663 | 0 |
| V20 | `float64` | 275,663 | 0 |
| V21 | `float64` | 275,663 | 0 |
| V22 | `float64` | 275,663 | 0 |
| V23 | `float64` | 275,663 | 0 |
| V24 | `float64` | 275,663 | 0 |
| V25 | `float64` | 275,663 | 0 |
| V26 | `float64` | 275,663 | 0 |
| V27 | `float64` | 275,663 | 0 |
| V28 | `float64` | 275,663 | 0 |
| Amount | `float64` | 32,767 | 0 |
| Class | `int64` | 2 | 0 |
