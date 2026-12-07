# AGENTS.md — conventions for working in AURA

Operational guide for any coding agent or engineer picking this repository up. Read this file
before changing code, then read `docs/ARCHITECTURE.md` for component boundaries and
`docs/DEVELOPMENT_PLAN.md` for what belongs to the current phase.

## 1. What this repository is

AURA is an end-to-end financial fraud detection platform: ingestion, leakage-safe ML, model
serving and drift monitoring. It is a portfolio project judged on engineering quality, so
correctness, reproducibility and honesty about results matter more than features.

**Never** invent model outputs, metrics, dataset statistics or drift values, and never ship a
UI number that is not backed by a real API response. If something is not implemented, the code
and UI must say so explicitly.

## 2. Current state

- Phase: **8 — full-stack fraud intelligence platform** (implemented; backend, frontend, Docker and tests added). `src/ingestion/*`,
  `src/analysis/{descriptive,stats}.py`, `src/preprocessing/{split,preprocessor,validation}.py`,
  `src/features/{spec,build}.py`, `src/models/{base,config,baseline,trainer,persistence}.py` and
  `src/evaluation/{metrics,report}.py` are real and unit-tested. Both Phase 3 notebooks were
  executed end to end on `data/raw/creditcard.csv`, `docs/DATA_NOTES.md` records the measured
  findings (284,807 rows x 31 columns, 492 frauds, 0.172749 %), `scripts/build_features.py`
  builds chronological, train-fitted feature matrices from it, and `scripts/train_models.py`
  trains Logistic Regression, Random Forest and XGBoost on the training window only and scores
  them on validation (XGBoost AP 0.7761 on this run).
- Split and feature policy live in `configs/split.yaml` and `configs/features.yaml`. The split is
  chronological with timestamp-group boundaries; preprocessing is fitted on the training window
  only; `Class`, `Time` and raw `Amount` are never model features. Do not add features outside
  the allowlist without documenting their temporal safety.
- Model bundles exist under `artifacts/models/` (git-ignored) and a comparison report under
  `docs/reports/`. No API route, DAG or frontend page exists yet. Do not reference non-existent
  modules from documentation as if they work.
- Training data is supplied by the user at `data/raw/creditcard.csv`; it is git-ignored and
  must never be committed, bundled or fabricated. The file is present locally only: validation
  passed with **0 errors and 1 warning** (`duplicate_rows`, 1,081 rows), and
  `data/processed/manifest.json` plus `docs/reports/data_quality_report.{json,md}` were generated
  from it. Never quote dataset statistics that were not produced by a real run, and never add the
  CSV or its derived tables to Git.
- The Phase 3 notebooks are description-only: they fit no model, fit no scaler and apply no
  resampling. Keep them that way; preprocessing lives in `src/preprocessing` and
  `src/features`.

## 3. Environment facts

| Item | Value |
| --- | --- |
| OS | Windows 11, shell is **Git Bash** (POSIX syntax) |
| Python | 3.13.14 default (`python` / `python3`); 3.14.7 via `py -3.14`; **no 3.12 installed** |
| Supported range | `>=3.12,<3.14` (declared in `pyproject.toml`) |
| Git | 2.56.0.windows.2 |
| Package manager | `pip` with a local `.venv`; keep `pyproject.toml` as the single source of deps |

Windows specifics:

- Write paths with forward slashes; backslashes are escape characters in bash.
- Use `rm`, `mv`, `cp`, `ls` — not `del`, `move`, `copy`, `dir`.
- `python -m venv .venv && source .venv/Scripts/activate` on this host (not `bin/activate`).
- Do not run `sudo`/elevation; do not silently install system-wide packages.

## 4. Commands

```bash
# environment
python -m venv .venv && source .venv/Scripts/activate
pip install -e ".[core,ml,api,dev]"

# structure / quality gates
python scripts/verify_structure.py
pytest -q                        # unit tests; real-data contract test runs when the CSV is local
pytest -m integration -q         # needs PostgreSQL / trained artefacts / real CSV
ruff check . && ruff format --check .
mypy

# data ingestion (Phase 2)
python scripts/download_data.py            # Kaggle CLI; --instructions for manual steps
python scripts/generate_reports.py         # validate + manifest + quality reports

# analysis (Phase 3) — needs the optional `analysis` extra
pip install -e ".[analysis]"
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_statistics.ipynb

# preprocessing / features (Phase 4) — writes only to data/processed/ (git-ignored)
python scripts/build_features.py
python scripts/build_features.py --no-partitions   # metadata only, no large CSVs

# model training (Phase 5) — writes bundles and reports, git-ignored artefacts
python scripts/train_models.py
```

Both notebooks stop with an actionable `RuntimeError` when `data/raw/creditcard.csv` is absent:
that is deliberate, so a missing dataset can never turn into fabricated output.

`generate_reports.py` exits `0` when validation passes, `1` when it finds blocking issues and
`2` when the dataset is missing. Reports are written even on `1` so the findings can be read.

Run the narrowest check that covers your change. Report honestly which checks you ran and which
you could not run (for example integration tests without a database).

## 5. Code conventions

- **Layout:** code lives in the required `src/<stage>/` packages or `api/`. Never create a
  parallel `aura/` package.
- **Typing:** all public functions and methods fully annotated; `mypy` settings are in
  `pyproject.toml`. Use `pandas.DataFrame` / `numpy.ndarray` types explicitly.
- **Docstrings:** module docstring plus Google-style docstrings on public callables, stating
  shape expectations (e.g. "returns `(n_samples, 30)`").
- **Logging:** standard-library `logging` via a module-level `logger = logging.getLogger(__name__)`.
  No `print` in library code. No secrets or raw PII in log messages.
- **Errors:** raise specific exceptions (`ValueError`, a project exception) with actionable
  messages; never `except: pass`.
- **Configuration:** read settings from environment variables (`.env` locally, real secrets in
  the deployment environment) or `configs/*.yaml`. Never hardcode credentials, hosts or paths
  that belong in configuration. `pydantic-settings` is the intended loader.
- **Formatting:** Ruff, line length 100, double quotes, import sorting enforced.
- **Module size:** one responsibility per module; keep data loading, transformation and
  modelling separate so each is importable and testable on its own.

## 6. Machine learning rules (non-negotiable)

1. **No leakage.** Fit scalers, encoders, imputers, resamplers and feature selectors on the
   training window only; apply them to validation/test. Never fit on the full dataset.
2. **Chronological evaluation.** Split by `Time` (train → validation → test). Never shuffle
   across time. The hold-out test window is touched once per final model.
3. **Threshold on validation.** Decide the operating threshold from validation data at a stated
   cost ratio; report test metrics at that fixed threshold *and* PR-AUC.
4. **Report the class imbalance.** Accuracy is meaningless here; lead with PR-AUC, precision,
   recall, F1 and confusion counts.
5. **Determinism.** Respect `RANDOM_SEED`; log the dataset hash, config and package versions
   with every run.
6. **Artefacts are disposable.** Models, encoders and reports go to `artifacts/` or MLflow —
   never into Git, never into `data/`.
7. **No fabricated numbers.** Empty states in the API/UI must say "no trained model" rather than
   return plausible-looking placeholder metrics.

## 7. Testing expectations

- Unit tests for every pure function: schema validation, feature transforms, metric helpers,
  threshold selection, drift calculations. Ingestion tests build synthetic frames in
  `tests/unit/conftest.py` and must never download Kaggle data.
- Golden/small fixtures that are clearly synthetic and labelled as such (e.g. a 20-row frame in
  `tests/` for shape logic) — allowed for tests, never presented as real data.
- Integration tests marked `@pytest.mark.integration` for PostgreSQL, Kafka and the trained-model
  path; they must skip cleanly, not fail, when the dependency is absent.
- FastAPI routes tested with `httpx`/`TestClient`; model loading mocked at the boundary.
- A change is done when its tests pass and the lint/type checks for the touched files pass.

## 8. Git conventions

- Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`, `perf:`,
  `ci:`, with a scope where useful (`feat(models): add xgboost trainer`).
- One logical change per commit; do not mix formatting churn with behaviour changes.
- Never commit: `.env`, credentials, `data/raw/*`, `data/processed/*`, `artifacts/`, `mlruns/`,
  `node_modules/`, `.next/`, logs.
- Do not rewrite history or force-push shared branches without explicit instruction.

## 9. Working agreement for agents

- Inspect existing files before editing; never delete or overwrite working code without saying
  why in the response.
- Stay within the requested phase. Do not start Phase 2+ work because it "seems useful".
- Prefer editing existing files over adding new ones; add a dependency only when the current
  stack genuinely cannot do the job, and add it to the correct extra in `pyproject.toml`.
- Keep the frontend free of hardcoded metrics; fetch from the API and render explicit empty and
  error states.
- After changes: run the relevant checks, then state exactly what was verified and what was not.
