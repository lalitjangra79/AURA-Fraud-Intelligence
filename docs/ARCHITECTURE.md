# AURA — Architecture

Status: Phase 8 implemented (full-stack platform added). Components marked *(planned)* do not exist yet; everything else is
implemented. The real dataset was validated in place (**0 errors, 1 duplicate warning**), both
Phase 3 notebooks were executed end to end on it, the Phase 4 pipeline builds chronological,
train-fitted feature matrices from it, and Phase 5 trains Logistic Regression, Random Forest and
XGBoost on the training window only and scores them on validation. `docs/DATA_NOTES.md` and
`docs/reports/model_comparison.md` record the measured findings. The raw CSV is user-supplied,
git-ignored and never committed.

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

### 4.1 `src/ingestion` (implemented, Phase 2)

| Module | Responsibility | Contract |
| --- | --- | --- |
| `schema.py` | Column contract | `EXPECTED_COLUMNS` (31, canonical order), `check_schema(df) -> SchemaCheck`, `column_dtypes(df)`, `schema_contract()` |
| `loader.py` | Read and fingerprint the raw file | `load_raw_transactions(path) -> pd.DataFrame`; `sha256_of_file(path)`; `fingerprint_file(path) -> FileFingerprint`; raises `DatasetNotFoundError` / `DatasetReadError` |
| `validator.py` | Value-level checks | `validate_transactions(df, config) -> ValidationResult` with stable `QualityIssue.code`s and `error`/`warning` severities |
| `manifest.py` | Provenance record | `build_manifest(df, path) -> DatasetManifest`, `write_manifest(manifest, path) -> Path` (JSON) |
| `quality_report.py` | Review artefact | `build_quality_report(df, validation, manifest) -> dict`, `render_markdown(report)`, `write_quality_reports(report, json_path=..., markdown_path=...)` |

Entry points: `scripts/download_data.py` (Kaggle CLI, refuses to overwrite without
confirmation, prints manual steps when unavailable) and `scripts/generate_reports.py`
(validate → manifest → reports; exit code 1 on blocking findings, 2 when the file is missing).

Validation rules, and why each severity was chosen:

| Check | Code | Severity | Rationale |
| --- | --- | --- | --- |
| Empty frame | `empty_dataset` | error | Nothing can be validated |
| Missing columns | `schema_missing_columns` | error | Not the contracted dataset |
| Unexpected columns | `schema_unexpected_columns` | warning | Extra columns are ignored, not fatal |
| Non-numeric dtype | `schema_dtype` | error | Breaks the numeric contract |
| Missing values | `missing_values` | error (configurable) | Completeness is a hard expectation |
| Duplicate rows | `duplicate_rows` | warning (configurable) | Real data contains duplicates; dropping them silently would change the data |
| Text in numeric column | `non_numeric_values` | error | Corruption or wrong delimiter |
| `±inf` | `infinite_values` | error | Unusable for modelling |
| `Class ∉ {0,1}` | `invalid_label_values` | error | Label is not a binary fraud flag |
| `Amount < 0` | `negative_amounts` | error (configurable) | Preserved and reported; refund vs. corruption is a human decision |
| `Time` decreasing | `unsorted_time` | warning | Sorting belongs to the splitting stage, which records it |

Rules: never mutate raw files; ingestion is the only module that reads `data/raw`. The
validator reports and never repairs, so the manifest describes exactly the bytes on disk.

### 4.1b `src/analysis` (implemented, Phase 3)

Read-only exploratory and inferential statistics. This package exists so that every number a
notebook reports comes from a typed, unit-tested function rather than from ad-hoc cell code. It
never fits a model, never resamples and never writes outside `docs/figures/`.

| Module | Responsibility | Contract |
| --- | --- | --- |
| `descriptive.py` | Describe the frame | `class_balance`, `numeric_overview`, `describe_by_class`, `amount_summary_by_class`, `add_time_features`, `hourly_profile`, `day_profile`, `duplicate_summary`, `missing_summary`, `label_correlation`, `correlation_matrix`, `outlier_summary`, `outlier_counts` |
| `stats.py` | Quantify and test differences | `wilson_interval`, `cohens_d`, `cliffs_delta`, `mann_whitney`, `chi_square_independence`, `benjamini_hochberg`, `compare_feature`, `compare_features`, `bootstrap_mean_interval` |

Design rules:

- **Inputs are never mutated.** Every function returns a new frame, a value or a frozen
  dataclass, so a notebook cannot corrupt the loaded dataset.
- **Reports, not repairs.** Duplicates, outliers and missing values are counted; nothing is
  dropped or imputed. Cleaning decisions belong to preprocessing and must be explicit.
- **Non-parametric by default.** The data has ~0.17% positives, heavy ties and skewed marginals,
  so the defaults are Mann-Whitney U with the asymptotic p-value, Cliff's delta, and
  Benjamini-Hochberg correction whenever many features are tested at once.
- **Bounded memory.** The bootstrap resamples in chunks, so a 284k-row sample does not allocate a
  resamples-by-rows index matrix.
- **Seeded and relative.** Notebooks seed NumPy and resolve every path from the project root.

Consumers: `notebooks/01_eda.ipynb`, `notebooks/02_statistics.ipynb`, and the findings recorded
in `docs/DATA_NOTES.md`. Tests: `tests/unit/test_analysis_*.py`.

### 4.2 `src/preprocessing` (implemented, Phase 4)

| Module | Responsibility | Contract |
| --- | --- | --- |
| `split.py` | Chronological partitioning, timestamp-group boundaries, per-partition summaries, split YAML | `SplitFractions`, `SplitConfig`, `chronological_split`, `assert_chronological_order`, `load_split_config`, `SplitResult`, `PartitionSummary` |
| `preprocessor.py` | Train-fitted state and its serialisation | `AmountScaler`, `FittedPreprocessor`, `fit_preprocessor`, `transform_frame` |
| `validation.py` | Pre-split audit, duplicate policy and cross-partition duplicate report | `audit_frame`, `assert_preprocessing_ready`, `duplicate_span_report` |

Design rules:

- **Fit once, on train.** `fit_preprocessor(train, spec)` accepts only a training frame and
  returns a frozen object; validation and test are transformed with its numbers. Fitting on the
  full file is not expressible through the API.
- **Chronology is asserted, not assumed.** `chronological_split` sorts by `Time` (stable), snaps
  each boundary forward to the next timestamp change, then requires
  `max(train.Time) < min(val.Time) < max(val.Time) < min(test.Time)`, complete row coverage and
  unique index labels.
- **No row is dropped.** Duplicates are counted (1,081 redundant copies in 773 groups on the real
  file) and their cross-partition span is reported; because identical rows share `Time`, the
  measured span is zero. No SMOTE, no imputation, no outlier removal.
- **Degenerate scales fail.** A near-constant training amount (standard deviation at floating
  point noise) raises instead of producing amplified features.

### 4.3 `src/features` (implemented, Phase 4)

| Module | Responsibility | Contract |
| --- | --- | --- |
| `spec.py` | Declarative allowlist, target exclusion, YAML loading, frame validation | `FeatureSpec`, `AmountFeatures`, `TimeFeatures`, `load_feature_spec`, `default_feature_spec` |
| `build.py` | Stateless column transforms and input-domain checks | `validate_feature_inputs`, `log1p_amount`, `hour_of_day`, `assemble_features`, `assert_no_forbidden_columns` |

Feature set (31 columns, `configs/features.yaml`):

- `V1`–`V28` passed through unchanged under their source names. They are anonymised PCA-style
  projections: the specification says *which component* a model consumes, never what it means.
- `amount_log1p` = `log1p(Amount)`, computed after the domain check `Amount ≥ 0` and finite.
- `amount_log1p_scaled` = train-fitted z-score of `amount_log1p`.
- `hour_of_day` = `(Time // 3600) % 24`, computed from the row's own `Time`.
- Excluded: `Class` (target), `Time` (ordering axis), `Amount` (represented by the two
  transforms), `day_index` (would encode the partition over a two-day window).

Every transform is per-row, so a row's features cannot depend on another row's amount or time.
The allowlist is validated at build time and once more against the produced frame.

### 4.4 `src/models` (implemented, Phase 5)

- `base.py`: `ModelConfig`, `TrainingResult`, `ModelError`, `ModelDependencyError`.
- `config.py`: `ModelsConfig`, `load_models_config` (YAML; reserved keys rejected).
- `baseline.py`: `build_logistic_regression` (`class_weight="balanced"`),
  `build_random_forest` (`class_weight="balanced_subsample"`), `build_xgboost`
  (`scale_pos_weight = n_negative / n_positive` from training labels only), `build_estimator`.
- `trainer.py`: `train_and_evaluate` fits on the training partition only and scores validation;
  `predict_scores`, `validate_feature_matrix`, `scale_pos_weight_from_labels`.
- `persistence.py`: `save_bundle` / `load_bundle` writing `model.joblib` + `metadata.json`
  (feature spec, preprocessor, dataset and preprocessing SHA-256, seed, config, versions,
  timestamp, validation metrics, pickle/joblib trust warning).
- `configs/models.yaml`: candidates, seed 42, threshold 0.5, primary metric average precision.
- `scripts/train_models.py`: end-to-end training entry point; writes bundles to
  `artifacts/models/` and reports to `docs/reports/`.
- `IsolationForest` unsupervised benchmark and MLflow tracking remain planned (Phase 6+).

### 4.5 `src/evaluation` (implemented, Phase 5)

- `metrics.py`: `evaluate_predictions`, `ConfusionMatrix`, `EvaluationMetrics`,
  `validate_scores`, `rank_by_average_precision`; fraud is the positive class; threshold 0.5
  recorded explicitly; AP/ROC-AUC/precision/recall/F1/confusion/FP/FN and classification report;
  undefined metrics stored as `None` and named; accuracy informational only.
- `report.py`: `build_comparison_payload`, `render_markdown`; machine-readable comparison with
  reproducibility and `test_partition_used: false`.
- Threshold selection at a stated cost ratio and Brier score remain planned (Phase 7).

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
