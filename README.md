# AURA — Enterprise Fraud Intelligence Platform

AURA is an end-to-end financial fraud detection platform built as a professional portfolio
project for Data Scientist and Machine Learning Engineer roles. It covers the whole lifecycle
of a real fraud model: data acquisition and validation, statistical analysis, leakage-safe
feature engineering, imbalanced classification, explainability, model serving, and production
monitoring with drift detection.

> **Status: Phase 9 (reliability and portfolio readiness) implemented.** FastAPI backend,
> Next.js analyst dashboard, Docker Compose stack with healthchecks and restart policies,
> PostgreSQL persistence, GitHub Actions CI and 179 passing unit tests; see
> [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). The repository contains the
> scaffold, documentation, tooling, the ingestion/validation layer, the Phase 3 analysis, the
> Phase 4 chronological split plus train-fitted feature pipeline, and the Phase 5 training of
> Logistic Regression, Random Forest and XGBoost on the training window only, scored on
> validation. The user-supplied `data/raw/creditcard.csv` was validated in place —
> **0 errors, 1 duplicate warning** — both Phase 3 notebooks were executed end to end on it,
> `scripts/build_features.py` builds 60/20/20 chronological partitions and 31 allowlisted
> features from it, and `scripts/train_models.py` trains three candidates and writes
> `docs/reports/model_comparison.{json,md}` plus bundles under `artifacts/models/`.
> [docs/DATA_NOTES.md](docs/DATA_NOTES.md) records the measured findings and the split rationale.
> The raw file and all derived tables and models are git-ignored and **not committed**. **No
> metric shown anywhere in this project is invented**: numbers are published only once produced
> by real runs on the real dataset.

---

## Objectives

1. **Real data, real models.** Train on the public [ULB Credit Card Fraud Detection
   dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions,
   492 frauds, 0.172%). No synthetic stand-ins presented as real data.
2. **Correct evaluation of a 0.17% minority class.** Chronological splits, PR-AUC first,
   explicit threshold optimisation, cost-aware reporting.
3. **No data leakage.** Scalers, encoders and resamplers are fitted on training data only;
   the chronological test period is never resampled or rescaled into.
4. **Explainable decisions.** SHAP global and per-transaction attributions surfaced through the
   API, because fraud analysts must justify blocks.
5. **Operable system.** Reproducible training via MLflow, a FastAPI scoring service,
   PostgreSQL persistence, drift monitoring with Evidently, Kafka/Spark streaming path, and a
   Next.js analyst dashboard backed entirely by live API data.
6. **Engineering discipline.** Typed, modular code; unit and integration tests; CI on every
   push; containerised local stack.

## Architecture at a glance

```
                 ┌──────────────────────────────────────────────────────────┐
                 │                     Analyst dashboard                    │
                 │          Next.js + TypeScript (responsive, SSR)          │
                 └───────────────▲──────────────────────────────────────────┘
                                 │ REST / JSON
                 ┌───────────────┴──────────────────────────────────────────┐
                 │                  FastAPI scoring service                 │
                 │  /health  /predict  /predict/batch  /metrics  /drift     │
                 └──────▲────────────────────────────▲──────────────────────┘
                        │ model artefact + SHAP      │ SQL
        ┌───────────────┴──────────┐     ┌───────────┴──────────────────────┐
        │  ML layer (src/*)        │     │  PostgreSQL                      │
        │  ingestion → validation  │     │  predictions, explanations,      │
        │  → features → models     │     │  monitoring snapshots            │
        │  → evaluation → SHAP     │     └──────────────────────────────────┘
        └──────▲───────────▲───────┘
               │           │
   ┌───────────┴──┐   ┌────┴─────────────┐   ┌─────────────────────────────┐
   │ MLflow       │   │ Evidently drift  │   │ Kafka + PySpark (Phase 11)  │
   │ tracking     │   │ reports          │   │ streaming ingestion/scoring │
   └──────────────┘   └──────────────────┘   └─────────────────────────────┘
```

Full component responsibilities, data contracts and design decisions:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Phased delivery roadmap: [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md).

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.12 (3.13 supported; see *Environment notes*) |
| Data / ML | pandas, NumPy, scikit-learn, XGBoost, SHAP |
| Experiments | MLflow |
| Monitoring | Evidently, PSI/KS drift checks |
| Serving | FastAPI, Uvicorn, Pydantic v2 |
| Storage | PostgreSQL (SQLAlchemy + psycopg 3) |
| Streaming / batch | Apache Kafka, PySpark |
| Scheduling | Apache Airflow (`pipelines/airflow`) |
| Frontend | Next.js (App Router), TypeScript, Tailwind CSS |
| Packaging / runtime | uv or pip + venv, Docker Compose |
| Quality | pytest, Ruff, MyPy, GitHub Actions |

All components are free and open source. No paid API is used.

## Repository layout

```
AURA-Fraud-Intelligence/
├── api/                     # FastAPI application (routes, schemas, service layer)
├── configs/                 # YAML configuration: data, features, models, monitoring
├── data/
│   ├── raw/                 # creditcard.csv (git-ignored, downloaded by the user)
│   ├── processed/           # leakage-safe feature tables (git-ignored)
│   └── external/            # reference/lookup data (git-ignored)
├── docker/                  # Dockerfiles and service configuration
├── docs/                    # ARCHITECTURE.md, DEVELOPMENT_PLAN.md, method notes
├── frontend/                # Next.js + TypeScript analyst dashboard
├── notebooks/               # Exploratory analysis only; no production logic
├── pipelines/
│   ├── airflow/             # DAGs orchestrating training and monitoring
│   └── spark/               # PySpark batch/streaming jobs
├── scripts/                 # Operational entry points (download, train, verify)
├── src/
│   ├── ingestion/           # Dataset acquisition, schema contracts, raw loading
│   ├── analysis/            # EDA and statistical helpers (Phase 3; notebooks only)
│   ├── preprocessing/       # Validation, cleaning, chronological splitting
│   ├── features/            # Feature engineering (leakage-safe)
│   ├── models/              # Estimators, training, persistence
│   ├── evaluation/          # Metrics, threshold optimisation, reports
│   ├── explainability/      # SHAP attribution
│   └── monitoring/          # Drift detection and performance tracking
├── tests/
│   ├── unit/                # Fast, isolated
│   └── integration/         # Requires PostgreSQL / artefacts
├── .github/workflows/       # CI (lint, type-check, tests)
├── .env.example             # Documented configuration template
├── .gitignore
├── AGENTS.md                # Conventions for future coding sessions
└── pyproject.toml           # Metadata, dependency extras, tool configuration
```

## Getting the dataset

The dataset is **not** committed (see `.gitignore`). Obtain it yourself, then place it at
`data/raw/creditcard.csv`.

**Option A — manual download**

1. Open <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>.
2. Sign in and download `creditcardfraud.zip`.
3. Extract `creditcard.csv` into `data/raw/`.

**Option B — Kaggle CLI**

```bash
pip install kaggle
# Configure credentials once: ~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY)
mkdir -p data/raw
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip
```

Verify the file's SHA-256 against the checksum published with the dataset before training, and
never substitute a generated dataset.

Or use the provided helper, which downloads through the Kaggle CLI and refuses to replace an
existing file without an explicit `--overwrite` plus confirmation:

```bash
pip install -e ".[download]"      # optional Kaggle CLI extra
python scripts/download_data.py   # or --instructions for the manual steps
```

## Data ingestion and validation (Phase 2)

The ingestion layer turns the raw CSV into a verified, fingerprinted dataset. It reports
problems; it never repairs them. Raw files are read-only and duplicate or suspicious rows are
preserved for an explicit later decision.

| Module | Responsibility |
| --- | --- |
| `src/ingestion/schema.py` | The 31-column contract: names, order, dtypes, label domain |
| `src/ingestion/loader.py` | Locate, fingerprint (SHA-256) and parse the CSV; actionable errors for missing, empty or corrupted files |
| `src/ingestion/validator.py` | Value checks with stable issue codes and error/warning severities |
| `src/ingestion/manifest.py` | `DatasetManifest`: hash, size, shape, dtypes, missing/duplicate counts, class balance, `Time` range, UTC timestamp |
| `src/ingestion/quality_report.py` | JSON + Markdown report combining the manifest, validation findings and a column profile |

Validation covers: the 31 expected columns and their dtypes (unexpected schema changes),
missing values, duplicate rows, non-numeric and infinite values, a non-binary `Class`, negative
`Amount`, empty/corrupted files, and non-monotonic `Time` (warning, since sorting belongs to
the splitting stage).

Generate the artefacts (nothing is written unless the file loads):

```bash
python scripts/generate_reports.py
# data/processed/manifest.json          (git-ignored)
# docs/reports/data_quality_report.json (commit for reviewers)
# docs/reports/data_quality_report.md
```

Exit codes: `0` reports written and validation passed, `1` reports written but blocking issues
found, `2` dataset missing or unreadable. The script exits `1` for a failing dataset instead of
pretending it is usable.

**Validated on the real data:** `data/raw/creditcard.csv` is supplied locally (git-ignored, never
committed). Validation passed with **0 errors and 1 duplicate warning**, and the run wrote
`data/processed/manifest.json` (SHA-256 `76274b69…551a89`) plus
`docs/reports/data_quality_report.{json,md}`. `tests/integration/test_real_dataset_contract.py`
runs the full contract against the real file and skips cleanly when it is absent. Everything
else is unit-tested against small synthetic fixtures that are clearly labelled as test data.

## Exploratory and statistical analysis (Phase 3)

The analysis layer answers "what does this data actually look like?" before any feature is
engineered. The reusable statistics live in `src/analysis/` so they are unit-tested outside the
notebooks; the notebooks stay thin and executable top to bottom.

| File | Purpose |
| --- | --- |
| `src/analysis/descriptive.py` | Class balance, completeness profile, amount summaries by class, hour/day profiles, duplicate and missing counts, Spearman correlation with the label, Tukey outlier audit |
| `src/analysis/stats.py` | Wilson score interval, Mann-Whitney U (tie-corrected), Cliff's delta and Cohen's d, chi-square with Cramér's V, Benjamini-Hochberg FDR, seeded bootstrap interval |
| `notebooks/01_eda.ipynb` | Shape and dtypes, class imbalance, amount distributions, time patterns, `V1`–`V28` densities, correlation, outliers, duplicates and missing values — with an observation under every figure |
| `notebooks/02_statistics.ipynb` | Interval on the fraud rate, per-class descriptives, test-choice rationale, FDR-corrected feature comparisons, effect sizes, amount and hour-of-day tests, significance vs. practicality, limitations |
| `docs/DATA_NOTES.md` | Source, schema, measured profile, limitations, leakage risks, modelling implications |

Run them (they stop with an actionable error if the CSV is absent):

```bash
pip install -e ".[analysis]"          # matplotlib, seaborn, scipy, ipykernel, nbconvert
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_statistics.ipynb
```

Rules the notebooks enforce:

- The raw CSV is opened **read-only**; nothing is written back to `data/raw/`.
- **No model is fitted, no scaler is fitted and no resampling (SMOTE or otherwise) is applied.**
  EDA describes; it does not preprocess.
- Duplicates and outliers are **counted and kept** — dropping either would change the measured
  fraud rate, so that decision belongs to an explicit preprocessing step.
- All sampling is seeded (`RANDOM_SEED = 42`) and every path is resolved relative to the project
  root, so re-runs reproduce.
- If `data/raw/creditcard.csv` is missing, the load cell stops with an actionable message rather
  than fabricating data.

**Executed on the real data:** both notebooks were run end to end with `nbconvert` (16/16 and
11/11 code cells, no stored errors). The eight figures are in `docs/figures/`, the measured
profile and statistics are in `docs/DATA_NOTES.md`, and the validation evidence is in
`docs/reports/`. The raw CSV remains local and is not committed.

Helper functions are covered by `tests/unit/test_analysis_descriptive.py` and
`tests/unit/test_analysis_stats.py`; these tests run without the dataset.

## Preprocessing and feature engineering (Phase 4)

The Phase 4 pipeline turns validated rows into model matrices without ever letting the future or
validation/test data influence training.

| File | Purpose |
| --- | --- |
| `configs/split.yaml` | Chronological fractions (60/20/20) and column names |
| `configs/features.yaml` | Explicit feature allowlist, transforms and exclusions |
| `src/preprocessing/split.py` | Stable `Time` sort, timestamp-group boundaries, strict chronology assertions, per-partition summaries |
| `src/preprocessing/preprocessor.py` | `log1p(Amount)` + standard scale fitted on the training window only; frozen JSON state |
| `src/preprocessing/validation.py` | Pre-split audit and keep-and-report duplicate policy |
| `src/features/spec.py` | Allowlist loaded from YAML; target/`Time`/`Amount` excluded by construction |
| `src/features/build.py` | Per-row `amount_log1p`, `amount_log1p_scaled`, `hour_of_day`, `V1`–`V28` passthrough |
| `scripts/build_features.py` | Load → validate → audit → split → fit on train → transform → write spec, preprocessor and summary |

**Split strategy.** Rows are ordered by `Time` and cut into consecutive windows. A boundary that
would fall mid-timestamp is moved forward to the next timestamp group, so one second of traffic
is never divided between partitions, and exact duplicates (which share `Time`) can never straddle
a boundary. Duplicates are counted and preserved, never dropped. The measured run on the real
file produced:

| Partition | Rows | Fraud | Fraud % | `Time` range (s) |
| --- | ---: | ---: | ---: | --- |
| train | 170,888 | 360 | 0.2107 % | 0 – 120,396 |
| validation | 56,957 | 57 | 0.1001 % | 120,397 – 145,247 |
| test | 56,962 | 75 | 0.1317 % | 145,248 – 172,792 |

**Features (31).** `V1`–`V28` passed through under their source names (anonymised PCA
projections — no original financial meaning is implied), `amount_log1p`, its train-fitted
z-score `amount_log1p_scaled`, and `hour_of_day`. `Class`, `Time`, raw `Amount` and `day_index`
are excluded; `day_index` would almost identify the partition over a two-day window.

```bash
python scripts/build_features.py
python scripts/build_features.py --no-partitions   # metadata only
# data/processed/phase4/feature_spec.json
# data/processed/phase4/preprocessor.json
# data/processed/phase4/partition_summary.json
# data/processed/phase4/{train,validation,test}.csv.gz  (git-ignored)
```

Exit codes: `0` built, `1` validation/config/preprocessing failure, `2` dataset missing. No SMOTE,
no imputation, no row deletion and no model training happen here. Leakage tests cover chronological
order, timestamp-disjoint boundaries, target exclusion, train-only scaler statistics,
validation/test irrelevance, future-row invariance, single-row serving parity and determinism.

## Model training and evaluation (Phase 5)

Phase 5 trains three supervised candidates on the training window only and scores them on
validation. The test partition is reconstructed by the pipeline but is never transformed,
scored or used for selection.

| File | Purpose |
| --- | --- |
| `configs/models.yaml` | Candidates, seed 42, threshold 0.5, primary metric average precision |
| `src/models/base.py` | `ModelConfig`, `TrainingResult`, exceptions |
| `src/models/config.py` | `ModelsConfig`, `load_models_config` |
| `src/models/baseline.py` | LR (`class_weight="balanced"`), RF (`class_weight="balanced_subsample"`), XGBoost (`scale_pos_weight` from training labels) |
| `src/models/trainer.py` | `train_and_evaluate`, `predict_scores`, feature-order and target checks |
| `src/models/persistence.py` | `save_bundle` / `load_bundle` with provenance and pickle/joblib trust warning |
| `src/evaluation/metrics.py` | AP/ROC-AUC, precision, recall, F1, confusion matrix, FP, FN, classification report |
| `src/evaluation/report.py` | Machine-readable comparison payload and Markdown rendering |
| `scripts/train_models.py` | End-to-end training entry point |

**Imbalance strategy.** Class weighting only, derived from training labels: Logistic Regression
uses `class_weight="balanced"`, Random Forest uses `class_weight="balanced_subsample"`, and
XGBoost uses `scale_pos_weight = n_negative / n_positive`. No SMOTE and no resampling.

**Metrics.** Fraud is the positive class. Average precision (PR-AUC) is the primary comparison
metric because the positive class is about 0.17%; accuracy is reported only as informational.
The threshold is 0.5 and is recorded explicitly with every result. Undefined metrics (for example
AP or ROC-AUC on a single-class partition, or precision when nothing is predicted positive)
are stored as `None` and named in `undefined_metrics` rather than replaced by a plausible
number.

**Measured run on the real dataset** (validation only; test untouched):

| Model | Validation AP | ROC-AUC | Precision | Recall | F1 | FP | FN | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | 0.7604 | 0.9718 | 0.0227 | 0.8947 | 0.0443 | 2194 | 6 | 2.8 |
| random_forest | 0.7610 | 0.9689 | 0.9512 | 0.6842 | 0.7959 | 2 | 18 | 106.0 |
| xgboost | 0.7761 | 0.9740 | 0.6056 | 0.7544 | 0.6719 | 28 | 14 | 12.2 |

XGBoost has the highest validation average precision on this run. That is a validation-window
comparison, not a test result and not a production claim. The full report is at
`docs/reports/model_comparison.{json,md}` and the bundles are under `artifacts/models/`
(git-ignored).

```bash
python scripts/train_models.py
# docs/reports/model_comparison.json
# docs/reports/model_comparison.md
# artifacts/models/{logistic_regression,random_forest,xgboost}/
```

Exit codes: `0` trained, `1` validation/configuration/preprocessing failure, `2` missing
artefact or dataset.

## Setup (Phase 1–5 scope)

```bash
# 1. Clone and enter the repository
git clone <your-remote-url> AURA-Fraud-Intelligence
cd AURA-Fraud-Intelligence

# 2. Create an isolated environment (Python 3.12 or 3.13)
python -m venv .venv
# Windows (Git Bash): source .venv/Scripts/activate
source .venv/bin/activate

# 3. Install the extras you need (see pyproject.toml)
#    add "analysis" to run the Phase 3 notebooks (matplotlib, seaborn, scipy)
pip install -e ".[core,ml,api,dev]"

# 4. Configure the environment
cp .env.example .env     # then edit values

# 5. Verify the scaffold, the ingestion layer and the analysis helpers
python scripts/verify_structure.py
pytest -q                # scaffold + ingestion + analysis + Phase 4 tests; real-data tests skip
ruff check .
mypy

# 6. Once the dataset is in place, validate it, write the reports and build features
python scripts/generate_reports.py
python scripts/build_features.py
```

Docker Compose, Kafka, Spark and Airflow services are introduced in later phases
(see the roadmap); nothing in Phase 1 requires them.

## API surface

The full contract, with request/response examples, is in [docs/API.md](docs/API.md); the live
OpenAPI schema is served at `/docs` when the API is running.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness, model-load status, database connectivity and startup asset issues |
| POST | `/api/predict` | Score one transaction with top-k SHAP contributions |
| POST | `/api/predict/batch` | Score a bounded batch, optionally returning a CSV download link |
| GET | `/api/transactions` | Paginated persisted transactions, filterable by predicted class |
| GET | `/api/transactions/{transaction_id}` | One persisted transaction |
| GET | `/api/alerts` | Paginated alerts raised at the operating threshold |
| GET | `/api/alerts/{alert_id}` | One alert |
| GET | `/api/models` | Active model version, threshold and metadata |
| GET | `/api/models/metrics` | Real evaluation metrics stored for the active model |
| GET | `/api/explainability/global` | Global SHAP feature ranking |
| GET | `/api/monitoring/health` | Service and data-health summary |
| GET | `/api/monitoring/drift` | Drift report (reports `not_available` until it is wired to a reference window) |
| POST | `/api/simulation/start` | Start replaying dataset transactions through the model |
| POST | `/api/simulation/stop` | Stop the replay loop |
| GET | `/api/simulation/status` | Authoritative simulation counters (used to resync after a reconnect) |
| WS | `/ws/simulation` | Live transaction stream (the dashboard reconnects with backoff) |

## Modelling approach

- **Split:** chronological by `Time` (train → validation → hold-out test). Test is never
  resampled, never used for threshold selection.
- **Models:** Logistic Regression (interpretable baseline), Random Forest, XGBoost
  (primary), Isolation Forest (unsupervised benchmark).
- **Imbalance:** class weighting and scale-aware thresholding as the default; resampling
  (SMOTE) only inside a `Pipeline` fitted on training folds, and only if it demonstrably
  improves validation PR-AUC.
- **Metrics:** Precision, Recall, F1, PR-AUC (primary), ROC-AUC, confusion matrix at the
  selected threshold, plus expected cost at a stated cost ratio.
- **Explainability:** SHAP TreeExplainer artefacts plus per-request top-k contributions.
- **Tracking:** every run logged to MLflow with data hash, config, metrics and artefact URIs.

## Screenshots

Placeholders — capture these from a local `docker compose up` run; no mock screenshots are
committed.

| View | File | What it shows |
| --- | --- | --- |
| Overview dashboard | `docs/figures/screenshot-overview.png` | KPIs from `/api/health` and `/api/models` |
| Transactions | `docs/figures/screenshot-transactions.png` | Server-side paginated transaction table |
| Explainability | `docs/figures/screenshot-explainability.png` | Global SHAP ranking and per-row contributions |
| Live monitoring | `docs/figures/screenshot-monitoring.png` | WebSocket stream, connection badge, reconciling counters |

## Model evaluation results

Validation results below come from real runs on the ULB Credit Card Fraud Detection dataset. The final selected model was subsequently evaluated once on the untouched chronological test partition in Phase 7. Test results are reported separately below.

| Stage | Model | Validation PR-AUC (AP) |
| --- | --- | --- |
| Phase 5 | Logistic Regression | see `docs/reports/model_comparison.md` |
| Phase 5 | Random Forest | see `docs/reports/model_comparison.md` |
| Phase 5 | XGBoost | 0.7761 |
| Phase 6 | Tuned XGBoost (selected) | 0.7873 |
### Phase 7 — Final hold-out test evaluation

The selected Phase 6 XGBoost model was evaluated on the untouched chronological test partition using the frozen threshold of 0.449.

| Metric | Test result |
| --- | ---: |
| Average Precision (PR-AUC) | 0.740491 |
| ROC-AUC | 0.879970 |
| Precision | 0.890625 |
| Recall | 0.760000 |
| F1-score | 0.820144 |
| True Positives | 57 |
| False Positives | 7 |
| True Negatives | 56,880 |
| False Negatives | 18 |

The test set contained 75 fraud cases. The model detected 57 and missed 18, with 7 false-positive predictions. These are offline evaluation results, not live dashboard performance.

The operating threshold is **0.449**, chosen on the validation window at a stated cost ratio
and then frozen for serving. Probabilities are isotonic-calibrated. Metrics lead with PR-AUC,
precision, recall, F1 and confusion counts — never accuracy, because the positive class is
0.172749% of the data.

## Running the demo

```bash
# 1. Full stack (PostgreSQL + API + dashboard)
docker compose up --build     # dashboard http://localhost:3000, API http://localhost:8000

# 2. Or run the API locally against SQLite
DATABASE_URL=sqlite:///./local.db uvicorn api.main:app --host 127.0.0.1 --port 8000
cd frontend && npm ci && npm run dev
```

With the stack up: open the dashboard, go to **Live Monitoring**, press **Start Simulation**
(the stream replays real dataset rows through the served model), then check **Transactions**
and **Alerts** for persisted results. Interactive API docs are at `/docs`.

## Limitations

- **No authentication.** Every route is open; `/docs` and `/openapi.json` are public. This is a
  portfolio project, not a production deployment.
- **Drift monitoring is not implemented.** `/api/monitoring/drift` returns `not_available` and
  the UI says so; no drift numbers are invented.
- **Live accuracy is not tracked.** There are no delayed labels, so
  `live_accuracy_available` is `false` and no accuracy figure is shown.
- **The simulation replays the real dataset** copied into the backend image; it is a demo loop,
  not production ingestion.
- **Offline test evaluation is complete.** Phase 7 metrics are reported above. Live accuracy is unavailable because the simulation does not receive delayed ground-truth labels.
- **Kafka, Spark, Airflow and Evidently are not wired up**; they remain roadmap items.
- Startup asset problems are logged and surfaced in `/api/health` rather than crashing the
  service, because `artifacts/` and `data/raw/` are git-ignored and absent from a fresh clone.

## Environment notes

- Phase 1 was scaffolded on Windows 11 with Git Bash. `python` resolves to **3.13.14**
  (3.14.7 also present); no 3.12 interpreter is installed on this machine, so
  `requires-python = ">=3.12,<3.14"` keeps the documented target (3.12) and the local
  interpreter (3.13) both valid. Docker images pin 3.12 for CI parity.
- Commands in the docs use POSIX syntax (Git Bash on Windows).

## Roadmap

See [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md) for phased deliverables and exit
criteria. Phase 1 (foundation) is complete: structure, tooling, documentation, environment
verification. Phase 2 (ingestion and validation) is implemented and unit-tested; validation
passed on the real file with 0 errors and 1 duplicate warning. Phase 3 (EDA and statistics) is
**complete**: both notebooks were executed on the real dataset and `docs/DATA_NOTES.md` holds the
measured findings. Phase 4 (preprocessing and feature engineering) is complete: the pipeline
splits chronologically and fits preprocessing on the training window only. Phase 5 (baseline and candidate models) is complete: Logistic Regression, Random Forest and XGBoost were trained on the training window only and scored on validation; XGBoost has the highest validation average precision (0.7761) on this run. The test partition was not scored. Phase 6 (model optimization, threshold selection and explainability) is complete: bounded tuning selected tuned XGBoost (validation AP 0.7873); cost-sensitive operating threshold 0.449 frozen from validation; isotonic calibration applied; SHAP global and local explanations generated. The test partition was not scored. Phase 7 (serving API), Phase 8 (full-stack platform) and Phase 9 (reliability and portfolio readiness) are complete: a FastAPI service that verifies the frozen bundle and threshold, a Next.js dashboard backed only by live API data, Docker Compose with healthchecks and restart policies, GitHub Actions CI, and 179 passing unit tests.

## License

MIT. The ULB dataset retains its own license; see the Kaggle page for terms of use.
