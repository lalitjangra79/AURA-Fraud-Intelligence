# AURA — Development Plan

Phased roadmap from scaffold to a deployed, monitored platform. Each phase lists its goal,
deliverables and exit criteria. A phase is complete only when its exit criteria are met and
verified — not when the code "looks done". Later phases must not start before the current one's
exit criteria pass.

Status legend: ✅ complete · 🔄 in progress · ⬜ not started

---

## Phase 0 — Environment discovery ✅

**Goal:** know what the machine can run before choosing commands.

**Done**
- Windows 11, Git Bash, Git 2.56.0.
- `python` / `python3` = 3.13.14; `py -3.14` = 3.14.7; **no 3.12 interpreter**.
- Workspace empty apart from tooling metadata; no pre-existing AURA code to preserve.

**Consequence:** `requires-python = ">=3.12,<3.14"`; Docker images pin 3.12 so CI and local
development stay compatible, and local work runs on 3.13. This is documented in README/AGENTS.

---

## Phase 1 — Project foundation ✅

**Goal:** a clean, documented, verifiable skeleton with no ML logic.

**Deliverables**
- Required directory tree (`data/`, `notebooks/`, `src/*`, `api/`, `frontend/`, `pipelines/*`,
  `tests/*`, `configs/`, `docker/`, `docs/`, `scripts/`, `.github/workflows/`).
- `README.md` (objectives, architecture, setup, dataset instructions).
- `AGENTS.md` (conventions, environment facts, ML rules).
- `docs/ARCHITECTURE.md`, this plan, `.gitignore`, `.env.example`, `pyproject.toml`.
- `scripts/verify_structure.py` + its unit test; Git repository initialised.

**Exit criteria**
- Structure verifier exits 0 (directories, files, parseable `pyproject.toml`).
- `pytest` passes the scaffold test; `ruff check` clean on existing Python.
- `git status` clean after the initial commit; no data, secrets or artefacts tracked.

---

## Phase 2 — Data acquisition and validation 🔄 implemented, real-data verification pending

**Goal:** trustworthy, reproducible access to the real dataset.

**Delivered**
- `scripts/download_data.py`: Kaggle CLI download with `--overwrite` + confirmation, manual
  instructions, optional `--expect-sha256`; exit codes distinguish refusal (2) from missing CLI
  (3).
- `src/ingestion/schema.py` (31-column contract), `loader.py` (hash + parse with actionable
  errors), `validator.py` (schema, missing, duplicate, non-numeric, infinite, label domain,
  negative amount, unsorted time), `manifest.py`, `quality_report.py`.
- `scripts/generate_reports.py` → `data/processed/manifest.json`,
  `docs/reports/data_quality_report.{json,md}`.
- 40 unit tests on synthetic fixtures in `tests/unit/test_ingestion_*.py` and
  `tests/unit/test_download_data.py`; a `slow`/`integration` contract test that skips while the
  real CSV is absent.

**Exit criteria**
- ✅ `python scripts/download_data.py` either places the real CSV or explains exactly what the
  user must do (verified for the instructions and missing-CLI paths).
- ⬜ Loading the real file produces a manifest with the fraud rate read from the data.
- ✅ Validation rejects corrupted/empty files with actionable errors (unit-tested); the real
  file is pending.

**Risks:** Kaggle credentials unavailable → ingester fails gracefully and the docs describe the
  manual path. **Open item:** run `python scripts/generate_reports.py` once
  `data/raw/creditcard.csv` exists and commit the resulting
  `docs/reports/data_quality_report.{json,md}`. Until then no real-data statistics are quoted
  anywhere in this repository.

---

## Phase 3 — Exploratory and statistical analysis ✅ complete (real-data run done)

**Goal:** understand the data well enough to engineer features and choose metrics honestly.

**Delivered**
- `src/analysis/descriptive.py`: class balance, column completeness profile, amount summaries per
  class, hour/day profiles derived from `Time`, duplicate and missing counts, Spearman
  correlation with the label, Tukey outlier audit. Pure transforms, no mutation of the input.
- `src/analysis/stats.py`: Wilson score interval, tie-corrected Mann-Whitney U, Cliff's delta and
  Cohen's d with magnitude labels, chi-square + Cramér's V, Benjamini-Hochberg FDR, and a
  chunked seeded bootstrap interval.
- `notebooks/01_eda.ipynb`: shape and dtypes, class imbalance (log axis + donut), amount
  distributions (`log1p` histogram, log box plot, ECDF), time structure (volume over the window,
  fraud rate per hour, per-day table), `V1`–`V28` class densities, correlation ranking and
  heatmap, outlier audit, duplicate/missing review — with an observation cell under every major
  figure.
- `notebooks/02_statistics.ipynb`: fraud-rate interval (Wilson + exact Clopper-Pearson),
  per-class descriptives, explicit test-choice table and normality diagnostics, BH-corrected
  feature comparisons, effect-size chart vs. adjusted significance, bootstrap interval on the
  median amount difference, hour-of-day chi-square, and sections on statistical vs. practical
  significance, limitations and modelling implications.
- `docs/DATA_NOTES.md`: source and licensing, full schema, the measured profile (284,807 rows ×
  31 columns, 492 frauds, 0.172749 %, Wilson/Clopper-Pearson intervals), measured amount and time
  summaries, the 30-feature BH-corrected comparison table with effect sizes, significance vs
  practical significance, data-quality limitations, eight concrete leakage risks, modelling
  implications and eight follow-up experiments.
- `tests/unit/test_analysis_descriptive.py`, `tests/unit/test_analysis_stats.py`: every helper is
  tested on small synthetic samples; no dataset required.
- Optional `analysis` extra (`matplotlib`, `seaborn`, `scipy`, `ipykernel`, `nbconvert`) so the
  notebooks' dependencies never leak into the core or ML installs.

**Exit criteria**
- ✅ Every claim in the notebooks is produced by executed cells on the real data. Both notebooks
  were run with `jupyter nbconvert --to notebook --execute --inplace` against
  `data/raw/creditcard.csv` (SHA-256 `76274b69…551a89`): `01_eda.ipynb` 16/16 code cells and
  `02_statistics.ipynb` 11/11 code cells, no stored error outputs. `scripts/generate_reports.py`
  passed validation (0 errors, 1 duplicate warning) and wrote the manifest and quality reports.
- ✅ Findings list the features likely to matter and the *non-viable* features, with reasons —
  `02_statistics.ipynb` §5 reports 30 features tested, 27 significant after BH, 22 with
  |Cliff's δ| ≥ 0.147; `docs/DATA_NOTES.md` §3–§6 records the measured values, the effect-size
  bands and the three features that are not significant (`V13`, `V15`, `V22`).
- ✅ No value in `docs/DATA_NOTES.md` is pending, estimated or copied from a published summary.

**Note on evidence quality:** the notebooks also show the limits of that evidence — 492 positives,
47.9978 hours of data, 1,081 duplicate rows, and non-independent bursts. Phase 4 must not read the
§5 p-values as feature-selection evidence; they are re-validated on a training window.

---

## Phase 4 — Preprocessing and feature engineering ✅ complete

**Goal:** a leakage-free, reproducible transform from raw rows to model matrices.

**Delivered**
- `src/preprocessing/split.py` — stable `Time` sort, 60/20/20 fractions from `configs/split.yaml`,
  boundaries snapped forward to the next timestamp group, strict chronology assertions, original
  index labels preserved, and measured per-partition row/fraud/rate/range summaries.
- `src/preprocessing/preprocessor.py` — `log1p(Amount)` plus a standard scale whose mean and
  standard deviation are fitted on the training window only; frozen state serialises to JSON and
  refuses a degenerate (near-constant) scale.
- `src/preprocessing/validation.py` — pre-split audit (missing cells, duplicates, zero/negative
  amounts, binary labels) and an explicit keep-and-report duplicate policy with a cross-partition
  duplicate count.
- `src/features/spec.py` — declarative allowlist loaded from `configs/features.yaml`, target
  exclusion, YAML/JSON round-trip and feature-frame validation.
- `src/features/build.py` — per-row `log1p(Amount)`, `hour_of_day`, passthrough `V1`–`V28`, and
  domain checks that reject negative/non-finite amounts, missing values and non-binary labels.
- `scripts/build_features.py` — load → validate → audit → split → fit on train → transform → write
  `feature_spec.json`, `preprocessor.json`, `partition_summary.json` and optional gzip partitions
  under `data/processed/phase4/` (git-ignored; raw data untouched).
- Tests: chronological order, timestamp-group boundaries, preserved identifiers, target never a
  feature, train-only scaling, validation/test irrelevance, future-row invariance, single-row
  serving parity, JSON round-trip, determinism, and clear failures for invalid data/configs.
  Real-data contract test skips when the CSV is absent.

**Measured run on the real dataset** (284,807 rows, 0 validation errors, 1 duplicate warning):

| Partition | Rows | Fraud | Fraud % | `Time` range (s) |
| --- | ---: | ---: | ---: | --- |
| train | 170,888 | 360 | 0.2107 % | 0 – 120,396 |
| validation | 56,957 | 57 | 0.1001 % | 120,397 – 145,247 |
| test | 56,962 | 75 | 0.1317 % | 145,248 – 172,792 |

31 features; scaler `mean=3.142309`, `std=1.656258` over 170,888 training rows; 1,081 redundant
rows in 773 duplicate groups preserved, 0 duplicate groups spanning partitions.

**Exit criteria**
- ✅ Preprocessing is fitted on training data only — enforced by the API shape
  (`fit_preprocessor(train_frame, spec)`), proven by tests that change validation/test values and
  by the real-data contract test (`fitted_rows == len(train)`).
- ✅ Serving-time transform reproduces training-time output for the same row — single-row vs batch
  parity test, plus a JSON round-trip of the frozen preprocessor.
- ✅ All tests pass without the full dataset (real-data tests skip cleanly when it is absent).
- ✅ No SMOTE, no imputation, no row deletion; no model trained in this phase.

---

## Phase 5 — Baseline and candidate models ✅

**Goal:** honest, leakage-free supervised baselines and a validation-only comparison.

**Delivered**
- `src/models/base.py`, `config.py`, `baseline.py`, `trainer.py`, `persistence.py`.
- `src/evaluation/metrics.py` and `src/evaluation/report.py`.
- `configs/models.yaml` (LR, RF, XGBoost; seed 42; threshold 0.5; primary metric AP).
- `scripts/train_models.py` (loads Phase 4 artefacts, verifies them, trains on train only,
  scores validation only, writes bundles and `docs/reports/model_comparison.{json,md}`).
- Model bundles under `artifacts/models/` (git-ignored) plus a machine-readable comparison
  report under `docs/reports/`.
- Tests: `tests/unit/test_evaluation_metrics.py`, `test_models_baseline.py`,
  `test_models_trainer.py`, `test_models_persistence.py`, `test_train_models_script.py`, and
  `tests/integration/test_phase5_real_training.py`.

**Measured run on the real dataset** (train only; validation scored; test untouched):

| Model | Validation AP | ROC-AUC | Precision | Recall | F1 | FP | FN | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.7604 | 0.9718 | 0.0227 | 0.8947 | 0.0443 | 2194 | 6 | 2.8 |
| random_forest | 0.7610 | 0.9689 | 0.9512 | 0.6842 | 0.7959 | 2 | 18 | 106.0 |
| xgboost | 0.7761 | 0.9740 | 0.6056 | 0.7544 | 0.6719 | 28 | 14 | 12.2 |

XGBoost has the highest validation average precision on this run (0.7761 vs 0.7610 and 0.7604).
This is a validation-window comparison only: it is not a test result, not a production claim,
and not a claim of superiority beyond the measured window.

**Exit criteria**
- ✅ Metrics from a real run on the real dataset are recorded in `docs/reports/model_comparison.json`
  and `.md` (no MLflow yet; tracking is Phase 9+).
- ✅ PR-AUC is the primary comparison metric; accuracy is reported only as informational.
- ✅ Test partition was not scored, tuned on or used for selection (`test_partition_used: false`).
- ✅ Model bundles record dataset SHA-256, preprocessing SHA-256, feature order, seed, config,
  library versions, training timestamp and pickle/joblib trust warning.
- ✅ All gates green: 176 tests passed, ruff clean, ruff format clean, mypy clean,
  `verify_structure.py` 70 checks passed, real pipeline exit 0.

---

## Phase 6 — Model optimization, threshold selection and explainability ✅

**Goal:** decide whether bounded tuning beats the Phase 5 validation baseline, freeze an
operating threshold on validation and provide SHAP explanations, with every decision recorded
as accepted or rejected on validation only.

**Delivered**
- `src/models/tuning.py` (and `src/models/optimization.py` alias): deterministic bounded
  hyperparameter search for Random Forest and XGBoost on validation average precision.
- `configs/tuning.yaml`: small search spaces suitable for a student laptop.
- `src/evaluation/threshold.py`: threshold grid, F1-optimal and cost-sensitive selection,
  precision-recall curve points, configurable relative costs.
- `configs/thresholds.yaml`: illustrative relative costs (FN=100, FP=1).
- `src/evaluation/calibration.py`: Brier score, reliability curve, optional isotonic calibrator
  fitted on training predictions only.
- `src/explainability/explainer.py`: SHAP TreeExplainer global importance, summary plot,
  local top-k explanations, graceful dependency handling.
- `scripts/optimize_models.py`: end-to-end Phase 6 pipeline, writes
  `docs/reports/phase6_optimization.{json,md}`, `threshold_analysis.md`,
  `explainability.md`, `shap_summary.png`, and `artifacts/models/phase6_selected/`.
- Tests: threshold, calibration, tuning, explainability.

**Measured run on the real dataset** (validation only; test untouched):

| Candidate | Validation AP |
| --- | ---: |
| logistic_regression (baseline) | 0.7604 |
| random_forest (baseline) | 0.7610 |
| xgboost (baseline) | 0.7761 |
| random_forest (tuned) | 0.7651 |
| xgboost (tuned) | 0.7873 |

Selected model: XGBoost tuned (AP 0.7873). Operating threshold: 0.449 (cost-sensitive,
illustrative FN/FP ratio 100:1; F1-optimal threshold identical on this run). Calibration:
isotonic calibrator fitted on training predictions reduced validation Brier from 0.000383 to
0.000300 and was applied. SHAP global importance and local explanations were generated on a
validation sample; summary plot saved.

**Exit criteria**
- ✅ The chosen tuned model beats the Phase 5 baseline on validation PR-AUC (0.7873 vs 0.7761).
- ✅ Operating threshold frozen from validation only; test partition untouched.
- ✅ Calibration fitted without validation/test leakage (fit on training predictions).
- ✅ SHAP explainability implemented with graceful dependency handling.
- ✅ Reports and versioned bundle written; tests pass.

Isolation Forest, SMOTE experiments and MLflow tracking remain future work.

---

## Phase 7 — Final untouched test evaluation ✅

**Goal:** evaluate the frozen Phase 6 model once on the chronological test partition.

**Deliverables**
- `scripts/evaluate_test.py`: verifies Phase 4/6 artefacts, reconstructs the frozen calibrator
  on training predictions, transforms and scores the test partition once, writes metrics,
  uncertainty estimates, plots and git-ignored prediction artefacts.
- `docs/reports/final_test_evaluation.{json,md}` plus confusion-matrix, precision-recall and
  calibration plots.
- Tests: frozen model loading, preprocessing fingerprint, feature order, test partition
  selection, frozen threshold enforcement, calibration integrity, metric calculations, no
  fitting/tuning, reproducible reports, missing/mismatched artefact failures.

**Measured result on the real test partition** (56,962 rows, 75 frauds; threshold 0.449):

| Metric | Value |
| --- | ---: |
| Average Precision | 0.7405 |
| ROC-AUC | 0.8800 |
| Precision | 0.8906 |
| Recall / fraud detection rate | 0.7600 |
| F1 | 0.8201 |
| False-positive rate | 0.000123 |
| TP / FP / TN / FN | 57 / 7 / 56,880 / 18 |
| Test Brier (calibrated) | 0.000427 |

Validation metrics remain separate: Phase 6 selected-model validation AP was 0.7873.

**Exit criteria**
- ✅ Frozen bundle and preprocessing fingerprint verified.
- ✅ Test partition verified against Phase 4 (56,962 rows, 75 frauds, 145,248–172,792 s).
- ✅ Threshold 0.449 enforced; no test-based selection or recalibration.
- ✅ Reports and plots generated; prediction artefacts git-ignored.
- ✅ Tests and quality checks pass.

---

## Phase 8 — Explainability ⬜

**Goal:** make every score defensible to a fraud analyst.

**Deliverables**
- `src/explainability/explainer.py`: global mean-|SHAP| ranking, beeswarm/dependence artefacts,
  local top-k contributions.
- Persisted explainer in the model bundle; parity tested between training-time and serving-time
  explanations.
- `docs/EXPLAINABILITY.md`: how to read the outputs and their limitations.

**Exit criteria**
- Global explanation computed on the real test window; top features consistent with Phase 3
  findings (or the discrepancy explained).
- Single-transaction explanation reproducible for the same input.

---

## Phase 9 — FastAPI serving ⬜

**Goal:** a production-shaped service backed by the trained bundle.

**Deliverables**
- `api/main.py`, `api/core/{settings,logging,errors}.py`,
  `api/routers/{health,predictions,metrics,monitoring}.py`, Pydantic schemas, model registry with
  lazy loading and caching.
- Endpoints: `/health`, `/predict`, `/predict/batch`, `/metrics`, `/monitoring/drift`.
- Unit tests with a stubbed registry; integration test with the real bundle; explicit 503 when no
  model is present.

**Exit criteria**
- All five endpoints respond correctly against the real bundle; OpenAPI schema valid.
- Batch limits, validation errors and error envelopes covered by tests.
- Measured p95 latency for single prediction reported from a real run (not estimated).

---

## Phase 10 — Frontend dashboard ⬜

**Goal:** enterprise-grade analyst UI where every number comes from the API.

**Deliverables**
- Next.js App Router + TypeScript + Tailwind; typed API client; shared layout, navigation,
  loading/empty/error states.
- Pages: Overview, Transaction Explorer, Fraud Analytics, Model Performance, Explainability,
  Monitoring.
- Responsive layout (desktop and mobile), accessible contrast and keyboard navigation.

**Exit criteria**
- With the API running and a model loaded, each page renders live data; with the API down, each
  page shows an explicit error/empty state.
- No hardcoded metric anywhere in `frontend/` (grep-verified).
- `npm run build` and `npm run lint` pass.

---

## Phase 11 — Streaming and batch with Kafka and PySpark ⬜

**Goal:** demonstrate the same model contract on a streaming path.

**Deliverables**
- `docker-compose.yml` with Postgres, Kafka, MLflow.
- Producer that replays dataset transactions to `KAFKA_TOPIC_TRANSACTIONS`.
- PySpark structured-streaming consumer that scores via the shared feature spec and writes
  results to `KAFKA_TOPIC_SCORES`/Postgres.
- PySpark batch job for large-scale feature aggregation.

**Exit criteria**
- End-to-end replay moves N transactions and writes N predictions, with throughput measured.
- Consumer restart resumes without duplicating stored predictions (idempotency verified).

---

## Phase 12 — Monitoring and drift ⬜

**Goal:** detect when the model's world changes.

**Deliverables**
- `src/monitoring/drift.py`: PSI per feature, KS test, prediction-distribution drift, label
  performance over time.
- Evidently report generation stored under `MONITORING_REPORT_DIR`, plus a stored summary used by
  `/monitoring/drift`.
- Monitoring page rendering the latest report and alert status.
- Tests for PSI/drift maths on constructed distributions with known expected values.

**Exit criteria**
- Deliberately shifted data produces a drift alert; unchanged data does not.
- Alert thresholds are configuration, documented in `.env.example`.

---

## Phase 13 — Orchestration and CI/CD ⬜

**Goal:** reproducible automation and quality gates.

**Deliverables**
- Airflow DAGs: train → evaluate → register; scheduled monitoring; backfill.
- GitHub Actions: Ruff, MyPy, pytest unit, integration with Postgres service, frontend build.
- Docker Compose profiles for the full stack; Dockerfiles pin Python 3.12.
- `.pre-commit-config.yaml` (Ruff, MyPy).

**Exit criteria**
- CI green on a clean clone without the dataset (data-dependent tests skip explicitly).
- A fresh machine can reach a running stack from the README alone.

---

## Phase 14 — Documentation and portfolio polish ⬜

**Goal:** make the engineering visible and reviewable.

**Deliverables**
- Final README with real screenshots, measured metrics table and architecture diagram.
- `docs/` completed: architecture, model card, data notes, explainability, ops runbook,
  decision log (ADRs).
- Short walkthrough video/script; honest "limitations and next steps" section.

**Exit criteria**
- Every published number is traceable to an MLflow run or an API response.
- No dead links, no placeholder metrics, no undocumented environment assumptions.

---

## Cross-phase guardrails

1. **No fabricated results** — at any phase, in any artefact, in any UI.
2. **No leakage** — splitting, fitting and threshold selection rules from `AGENTS.md` hold always.
3. **No unnecessary dependencies** — add to the correct `pyproject.toml` extra, justify in the PR.
4. **Tests with the code** — every phase ships unit tests; integration tests skip cleanly when
   services are absent.
5. **Docs track code** — a phase's docs are updated in the same change as its code.
