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

## Phase 2 — Data acquisition and validation 🔄 next

**Goal:** trustworthy, reproducible access to the real dataset.

**Deliverables**
- `scripts/download_data.py` (Kaggle CLI wrapper with clear guidance; refuses to fabricate data).
- `src/ingestion/loader.py`, `src/ingestion/schema.py`, `src/ingestion/manifest.py`.
- Schema contract: 31 columns, dtypes, label domain `{0,1}`, no nulls, `Amount ≥ 0`.
- Dataset manifest: SHA-256, row count, fraud count/rate, timestamp span.
- Unit tests on a small synthetic fixture (clearly labelled as test data); an optional
  `slow` test running the contract against the real CSV when present.

**Exit criteria**
- `python scripts/download_data.py` either places the real CSV or explains exactly what the user
  must do.
- Loading the real file produces a manifest; fraud rate ≈ 0.172% (reported from the data, not
  asserted from memory without checking).
- Validation rejects a corrupted file with an actionable error.

**Risks:** Kaggle credentials unavailable → ingester must fail gracefully and the docs already
describe the manual path.

---

## Phase 3 — Exploratory and statistical analysis ⬜

**Goal:** understand the data well enough to engineer features and choose metrics honestly.

**Deliverables**
- `notebooks/01_eda.ipynb`: class balance, amount distributions, `Time` structure (two-day
  window), fraud rate per hour, correlation with the label, PCA feature profiles, duplicate check.
- `notebooks/02_statistics.ipynb`: KS/chi-square comparisons for fraudulent vs legitimate
  transactions, effect sizes, uncertainty on the fraud rate, notes on what the PCA features can
  and cannot tell us.
- `docs/DATA_NOTES.md`: findings, known limitations (anonymised features, 48-hour window,
  no card/customer identifiers → no behavioural aggregation).

**Exit criteria**
- Every claim in the notebooks is produced by executed cells on the real data.
- Findings list the features likely to matter and the *non-viable* features, with reasons.

---

## Phase 4 — Preprocessing and feature engineering ⬜

**Goal:** a leakage-free, reproducible transform from raw rows to model matrices.

**Deliverables**
- `src/preprocessing/split.py` — chronological train/validation/test with boundary assertions.
- `src/preprocessing/validation.py` — range, duplicate and null audits.
- `src/features/build.py` — `log1p(Amount)`, hour-of-day/day index from `Time`, expanding-window
  amount deviations computed only from the past.
- `src/features/spec.py` — serialisable feature specification shared by training and serving.
- `configs/features.yaml`.
- Unit tests: split monotonicity, "no future information" test (permuting the future must not
  change a past row's features), determinism under `RANDOM_SEED`.

**Exit criteria**
- Independently verified that the preprocessor is fitted on training data only.
- Serving-time transform reproduces training-time output for the same row (parity test).
- All tests pass without the full dataset.

---

## Phase 5 — Baseline models ⬜

**Goal:** honest baselines that later models must beat.

**Deliverables**
- `src/models/baseline.py`: majority-class reference, Logistic Regression pipeline, Random Forest.
- `src/models/trainer.py`: one `train_model` interface returning a standard `TrainingResult`.
- MLflow tracking: params, metrics, artefacts, dataset hash, git commit.
- `configs/models.yaml`.

**Exit criteria**
- Metrics from a real run on the real dataset appear in MLflow (comparison table in docs).
- PR-AUC for the baseline is recorded as the bar to beat; recall at a fixed FPR is reported.

---

## Phase 6 — XGBoost and imbalance strategy ⬜

**Goal:** a strong primary model, with resampling decisions made empirically.

**Deliverables**
- XGBoost trainer with `scale_pos_weight`, early stopping on validation PR-AUC.
- Isolation Forest unsupervised benchmark for comparison.
- Optional SMOTE experiment inside a training-fold pipeline, recorded as accepted or rejected
  with evidence.
- Hyperparameter search on validation only (bounded, logged to MLflow).

**Exit criteria**
- The chosen model beats the baseline on validation PR-AUC; the comparison is documented.
- No test-window data influenced training, resampling or hyperparameters.

---

## Phase 7 — Evaluation and threshold optimisation ⬜

**Goal:** a frozen, defensible operating point and a complete evaluation report.

**Deliverables**
- `src/evaluation/metrics.py`, `threshold.py`, `report.py`.
- PR/ROC curves, confusion matrix at the chosen threshold, recall-at-FPR-budget, expected cost.
- Threshold selected on validation at a stated cost ratio; evaluated once on test.
- `docs/MODEL_CARD.md`: intended use, data, metrics, limitations, ethical notes, failure modes.

**Exit criteria**
- Reproducible report generated from the frozen bundle; numbers in the model card match the
  report byte-for-byte.
- Threshold rationale documented (not just "best F1").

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
