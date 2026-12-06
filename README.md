# AURA — Enterprise Fraud Intelligence Platform

AURA is an end-to-end financial fraud detection platform built as a professional portfolio
project for Data Scientist and Machine Learning Engineer roles. It covers the whole lifecycle
of a real fraud model: data acquisition and validation, statistical analysis, leakage-safe
feature engineering, imbalanced classification, explainability, model serving, and production
monitoring with drift detection.

> **Status: Phase 1 (project foundation).** The repository currently contains the scaffold,
> documentation and tooling. No model has been trained yet and **no metric shown anywhere in
> this project is invented**: metrics will only be published once they are produced by real
> runs on the real dataset.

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

## Setup (Phase 1 scope)

```bash
# 1. Clone and enter the repository
git clone <your-remote-url> AURA-Fraud-Intelligence
cd AURA-Fraud-Intelligence

# 2. Create an isolated environment (Python 3.12 or 3.13)
python -m venv .venv
# Windows (Git Bash): source .venv/Scripts/activate
source .venv/bin/activate

# 3. Install the extras you need (see pyproject.toml)
pip install -e ".[core,ml,api,dev]"

# 4. Configure the environment
cp .env.example .env     # then edit values

# 5. Verify the scaffold
python scripts/verify_structure.py
pytest -q                # currently covers the scaffold check
ruff check .
```

Docker Compose, Kafka, Spark and Airflow services are introduced in later phases
(see the roadmap); nothing in Phase 1 requires them.

## API surface (implemented in Phase 9)

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness and model-load status |
| POST | `/predict` | Score a single transaction with explanation |
| POST | `/predict/batch` | Score a batch (bounded size, validated schema) |
| GET | `/metrics` | Real evaluation metrics from the trained model |
| GET | `/monitoring/drift` | Current drift report versus reference window |

## Modelling approach (planned, not yet implemented)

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

## Environment notes

- Phase 1 was scaffolded on Windows 11 with Git Bash. `python` resolves to **3.13.14**
  (3.14.7 also present); no 3.12 interpreter is installed on this machine, so
  `requires-python = ">=3.12,<3.14"` keeps the documented target (3.12) and the local
  interpreter (3.13) both valid. Docker images pin 3.12 for CI parity.
- Commands in the docs use POSIX syntax (Git Bash on Windows).

## Roadmap

See [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md) for phased deliverables and exit
criteria. Phase 1 (foundation) is complete: structure, tooling, documentation, environment
verification.

## License

MIT. The ULB dataset retains its own license; see the Kaggle page for terms of use.
