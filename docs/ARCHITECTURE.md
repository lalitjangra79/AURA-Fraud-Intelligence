# AURA — Architecture

Status: Phase 1. This document describes the target architecture; components marked
*(planned)* do not exist yet. Nothing here should be read as a claim that code is implemented.

---

## 1. Problem statement

Card fraud detection on a stream of transactions where the positive class is 0.172% of the
data. The system must:

- score a transaction quickly and return a calibrated risk score plus the reasons behind it;
- be evaluated with metrics that survive extreme imbalance (PR-AUC, recall at a fixed
  false-positive budget), not accuracy;
- remain trustworthy over time — fraud patterns drift, so feature and score distributions must
  be monitored against a reference window;
- give analysts a dashboard where every number traces back to a real API response.

The primary dataset is the ULB *Credit Card Fraud Detection* set: 284,807 European
cardholder transactions over two days, 30 numeric features (28 PCA components `V1..V28`, plus
`Time` in seconds and `Amount`), label `Class ∈ {0, 1}`. It is obtained by the user from
Kaggle and never committed.

## 2. Design principles

1. **Stages are libraries, not scripts.** Each of `src/{ingestion,preprocessing,features,models,
   evaluation,explainability,monitoring}` exposes typed functions. CLI scripts, DAGs and the API
   only orchestrate them, so logic stays unit-testable.
2. **One artefact bundle = one deployable model.** The trained model, its preprocessing state,
   feature list, threshold, metrics and the SHAP explainer are versioned together (MLflow run
   plus a local bundle directory). The API loads exactly this bundle; it never re-derives
   preprocessing at request time.
3. **Time is the split axis.** The dataset's only honest generalisation test is the future.
4. **Explainability is a first-class output**, not a notebook afterthought: every prediction
   stores its top contributing features.
5. **Configuration over constants.** Paths, thresholds, cost ratios and connection strings come
   from environment variables and `configs/*.yaml`.
6. **Fail visibly.** Missing dataset or model → explicit error state in the API/UI, never a
   fabricated value.

## 3. Component diagram

```
                          ┌───────────────────────────────────────────────┐
                          │                 Frontend                    │
                          │  Next.js App Router + TypeScript + Tailwind   │
                          │  Overview · Explorer · Analytics · Model      │
                          │  Performance · Explainability · Monitoring    │
                          └───────────────────▲───────────────────────────┘
                                              │ fetch (REST, JSON, no secrets in browser)
┌─────────────────────────────────────────────┴─────────────────────────────┐
│                               FastAPI service                             │
│  routers/  health · predictions · metrics · monitoring · transactions     │
│  middleware: request id, structured logging, CORS, error envelopes        │
│  services: model_registry (bundle cache) · scoring · storage              │
└───────────────┬───────────────────────────────────────┬───────────────────┘
                │ in-process calls                       │ SQLAlchemy / psycopg3
┌───────────────▼───────────────────────────┐   ┌───────▼───────────────────┐
│                ML core (src/)             │   │        PostgreSQL         │
│ ingestion → preprocessing → features →    │   │ transactions              │
│ models → evaluation → explainability →    │   │ predictions               │
│ monitoring                                │   │ explanations              │
└───────┬───────────────────┬───────────────┘   │ model_versions            │
        │                   │                   │ drift_reports             │
┌───────▼────────┐  ┌───────▼─────────┐         │ datasets                  │
│    MLflow      │  │    Evidently    │         └───────────────────────────┘
│ runs, params,  │  │ drift + quality │
│ metrics, model │  │ HTML/JSON       │
└───────┬────────┘  └───────▲─────────┘
        │                   │
┌───────▼───────────────────┴───────────────┐   ┌───────────────────────────┐
│ Airflow DAGs (pipelines/airflow)          │   │ Kafka + PySpark           │
│ train · evaluate · backfill · monitor     │◄─►│ streaming ingest & scoring│
└───────────────────────────────────────────┘   │ (pipelines/spark)         │
                                                └───────────────────────────┘
```

## 4. Component responsibilities and contracts

### 4.1 `src/ingestion` (planned)

| Responsibility | Contract |
| --- | --- |
| Locate and verify the raw CSV, compute its SHA-256 | `load_raw_transactions(path) -> pd.DataFrame` with exactly 31 columns in canonical order |
| Enforce the schema (dtype, nullability, label domain) | raises `DataValidationError` listing offending columns/rows |
| Emit a dataset manifest (hash, row count, fraud rate, load time) | `DatasetManifest` dataclass, persisted to JSON |

Rules: never mutate raw files; ingestion is the only module that reads `data/raw`.

### 4.2 `src/preprocessing` (planned)

- **Validation:** schema, range checks (`Amount ≥ 0`, `Time ≥ 0`, `Class ∈ {0,1}`), duplicate
  detection, missing-value audit, and a documented stance on PCA-feature outliers (keep them —
  fraud is the outlier class).
- **Splitting:** `chronological_split(df, fractions=(0.6, 0.2, 0.2)) -> SplitFrames` on the
  sorted `Time` column, with an assertion that `max(train.Time) ≤ min(val.Time)` and likewise
  for test. Fraction boundaries are recorded in the model bundle.
- **Preprocessing objects:** `ColumnTransformer` (median impute + standard scale for `Amount`,
  `log1p(Amount)` as an engineered feature, `Time`-derived features excluded from the raw
  split-safe path) — fitted on the training window only.

Explicit non-goals: no global scaler, no stratification across the time axis, no SMOTE applied
to the test window.

### 4.3 `src/features` (planned)

- `hour_of_day`, `day_index`, `seconds_since_window_start` from `Time` (dataset spans ~48 h).
- Log-transformed amount, amount bucket, amount-vs-rolling-mean deviation computed **only from
  past** observations (expanding window, `shift(1)`), never from future rows.
- Optional unsupervised anomaly signals (Isolation Forest score) produced with a model fitted on
  training data; used as a feature only if it does not leak the label.
- Feature registry: names, dtype, transform, source column — serialised with the model.

### 4.4 `src/models` (planned)

- `LogisticRegression` baseline (`class_weight="balanced"`, `StandardScaler` pipeline).
- `RandomForestClassifier` (balanced subsample, depth-limited).
- `XGBoost` primary candidate (`scale_pos_weight`, early stopping on the validation PR-AUC).
- `IsolationForest` unsupervised benchmark (contamination from the training fraud rate).
- A single `train_model(config, splits) -> TrainingResult` interface so every estimator is
  interchangeable and evaluated identically.
- Persistence: MLflow run + `artifacts/<run_name>/` bundle (`model.json|joblib`,
  `preprocessor.joblib`, `threshold.json`, `metrics.json`, `feature_spec.json`,
  `explainer/`).

### 4.5 `src/evaluation` (planned)

- Metrics: precision, recall, F1, PR-AUC (average precision), ROC-AUC, Brier score, confusion
  matrix, and expected cost at a configured `cost_false_negative : cost_false_positive` ratio.
- Threshold selection on validation only: maximise F1 **and** report the recall-at-FPR-budget
  threshold; the chosen threshold is frozen into the bundle.
- Reports: JSON (machine-readable, consumed by the API) and Markdown/PNG (human-readable).

### 4.6 `src/explainability` (planned)

- `shap.TreeExplainer` for tree models, `LinearExplainer` for the logistic baseline.
- Global: mean |SHAP| ranking, beeswarm and dependence plots saved as artefacts.
- Local: top-k signed contributions per transaction, stored with the prediction and returned by
  `/predict` so the dashboard can render a waterfall.

### 4.7 `src/monitoring` (planned)

- Reference vs current window comparison: PSI per feature, KS test for numeric drift,
  prediction-distribution drift, and label-based performance when labels arrive late.
- Evidently `DataDriftPreset` report (HTML + JSON) stored under `monitoring/reports/`.
- Alerting rule: `share_of_drifted_columns > DRIFT_SHARE_THRESHOLD`.
- Endpoint `/monitoring/drift` serves the latest stored report; it never recomputes drift on the
  request path.

### 4.8 `api/` (planned)

Layers: `routers/` (HTTP), `schemas/` (Pydantic v2 request/response models), `services/`
(scoring, registry, storage), `core/` (settings, logging, errors).

| Endpoint | Behaviour |
| --- | --- |
| `GET /health` | `{status, model_loaded, model_version, data_available}`; 200 even when degraded, `status="degraded"` with a reason |
| `POST /predict` | Validated single transaction → score, threshold, decision, top-k SHAP reasons; 503 `model_not_loaded` if no bundle |
| `POST /predict/batch` | Bounded list (configurable max, default 1000) → per-row scores + summary; partial failures reported per row |
| `GET /metrics` | Metrics from the loaded bundle's evaluation report, including split boundaries and threshold |
| `GET /monitoring/drift` | Latest Evidently/PSI report with `generated_at`, window sizes, drifted features |

Cross-cutting: request-id logging, typed error envelope `{error: {code, message, details}}`,
CORS limited to configured origins, no secrets in responses, OpenAPI docs at `/docs`.

### 4.9 `frontend/` (planned)

Next.js App Router. Server components fetch from the API through a typed client
(`lib/api.ts`) using `NEXT_PUBLIC_API_BASE_URL`; charts via a lightweight library, tables
virtualised for large batches. Pages: Overview, Transaction Explorer, Fraud Analytics, Model
Performance, Explainability, Monitoring. Every page has loading, empty ("no trained model yet")
and error states. Metrics are never hardcoded.

### 4.10 `pipelines/` (planned)

- **Airflow DAGs:** `train_pipeline` (validate → features → train → evaluate → register),
  `monitoring_pipeline` (drift report), `backfill_pipeline`.
- **PySpark jobs:** batch feature aggregation; optional Kafka structured-streaming consumer that
  scores transactions through the same `src` feature contract.

## 5. Data model (PostgreSQL, planned)

```
datasets(id, path, sha256, rows, fraud_rate, loaded_at)
model_versions(id, mlflow_run_id, name, version, threshold, feature_spec jsonb, metrics jsonb, created_at)
transactions(id, external_id, occurred_at, amount, features jsonb, dataset_id)
predictions(id, transaction_id, model_version_id, score, threshold, decision, latency_ms, created_at)
explanations(id, prediction_id, feature, shap_value, rank)
drift_reports(id, model_version_id, generated_at, window_start, window_end, psi jsonb, summary jsonb)
```

Indices on `predictions(created_at)`, `predictions(model_version_id)`,
`transactions(occurred_at)`. Writes are idempotent per `external_id` where supplied.

## 6. Key design decisions

| ID | Decision | Rationale | Trade-off |
| --- | --- | --- | --- |
| ADR-1 | Chronological split by `Time` | Only leakage-free generalisation test for time-ordered fraud data; random splits inflate metrics | Test set is a single 2-day window, so metrics have variance; mitigated by reporting confidence intervals |
| ADR-2 | PR-AUC as primary metric | ROC-AUC is optimistic at 0.17% positives | PR-AUC is sensitive to the operating region; reports include the full curve |
| ADR-3 | Threshold chosen on validation, frozen in the bundle | Prevents test-set tuning and keeps serving consistent with evaluation | Threshold must be re-chosen when the cost ratio changes |
| ADR-4 | Class weighting before resampling | Preserves the real distribution; SMOTE on 30 anonymised PCA features yields dubious synthetic points | If SMOTE is tested, only inside a training-fold pipeline and only if it beats the baseline on validation |
| ADR-5 | `src/` as top-level package names | Required by the project specification; every stage is independently importable | Not a distributable PyPI name; packaging is internal-only |
| ADR-6 | Bundle = model + preprocessor + threshold + metrics + explainer | Serving cannot drift from training semantics | Larger artefacts; stored in MLflow, not Git |
| ADR-7 | API degrades explicitly (503/degraded) rather than serving a placeholder model | Honesty requirement: no fake predictions | Demo requires a trained bundle first |
| ADR-8 | PostgreSQL as system of record for predictions | Enables explorer, analytics and monitoring queries without re-scoring | Adds a dependency for local dev; Docker Compose provides it |

## 7. Security and privacy

- No real cardholder data; the ULB dataset is anonymised. Any future dataset must be treated as
  PII.
- Secrets only via environment variables (`.env` locally, secret store in deployment);
  `.env` is git-ignored, `.env.example` documents keys without values.
- API binds to `127.0.0.1` in development; CORS restricted to configured origins.
- No request bodies with full feature vectors are logged at INFO; only ids, score, decision and
  latency.
- Model artefacts are read-only at serving time; the API never writes into `artifacts/`.

## 8. Observability

- Structured JSON logs with request id, route, latency, outcome.
- `/health` includes model version so deploys are verifiable.
- Prediction latency recorded per request and summarised in `/metrics`.
- Drift reports stored with timestamps for trend history.

## 9. Testing strategy

| Level | Scope | Tooling |
| --- | --- | --- |
| Unit | Pure transforms, metric helpers, schema validation, threshold logic, drift math | pytest, pandas fixtures |
| Contract | API schemas and error envelopes with a stubbed registry | FastAPI TestClient |
| Integration | PostgreSQL persistence, bundle loading, end-to-end batch scoring | pytest `integration` marker, Dockerised Postgres |
| Data | Schema/dup/range assertions on the real CSV (marked `slow`) | pandas, `pytest.mark.slow` |
| CI | Lint, format check, type check, unit tests, integration with services | GitHub Actions |

## 10. Environments

| Environment | Purpose | Data | Services |
| --- | --- | --- | --- |
| Local | Development | `data/raw/creditcard.csv` | Docker Compose: Postgres, MLflow, Kafka (later) |
| CI | Automated checks | Minimal synthetic fixtures (labelled as test data) | Postgres service container |
| Demo/portfolio | Reviewer walkthrough | Real dataset, retrained bundle | Compose stack + Next.js build |

## 11. Scaling path

- Ingestion and batch scoring move to PySpark when row counts exceed single-node memory.
- Kafka becomes the write path for streaming scores; the API keeps synchronous scoring for the
  dashboard.
- Model registry: MLflow model versions replace bundle directories; the API resolves
  `MODEL_URI` at startup and caches it.
- Postgres partitioning on `predictions(created_at)` for high-volume retention.

## 12. Open questions (resolved in later phases)

1. Exact cost ratio for threshold selection — needs a stated business assumption in Phase 7.
2. Whether `Time`-derived features help or merely encode the dataset's two-day window.
3. Whether to expose SHAP for batch responses (cost) or only top-k for single predictions.
4. Retention policy for stored predictions.
