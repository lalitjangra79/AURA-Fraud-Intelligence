# AURA API

Base URL: `http://127.0.0.1:8000`

## Endpoints

- `GET /api/health` - service, model and database health.
- `POST /api/predict` - score one transaction.
- `POST /api/predict/batch` - score a CSV upload.
- `GET /api/transactions` - paginated transaction history.
- `GET /api/transactions/{id}` - transaction detail.
- `GET /api/alerts` - list alerts.
- `GET /api/alerts/{id}` - alert detail.
- `PATCH /api/alerts/{id}` - update alert status.
- `GET /api/models` - model versions.
- `GET /api/models/metrics` - frozen model metrics and historical test evaluation.
- `GET /api/explainability/global` - global SHAP importance.
- `GET /api/monitoring/drift` - drift status.
- `GET /api/monitoring/health` - prediction distribution.
- `POST /api/simulation/start` - start simulation.
- `POST /api/simulation/stop` - stop simulation.
- `GET /api/simulation/status` - simulation status.
- `WS /ws/simulation` - simulation event stream.

OpenAPI docs are available at `/docs`.
