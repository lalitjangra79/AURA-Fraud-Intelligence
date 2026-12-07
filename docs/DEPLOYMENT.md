# Deployment

## Local

```bash
cp .env.example .env
pip install -e ".[core,ml,api,dev]"
python scripts/verify_structure.py
uvicorn api.main:app --host 127.0.0.1 --port 8000
cd frontend && npm install && npm run dev
```

## Docker

```bash
docker compose up --build
```

Services:
- PostgreSQL on 5432
- Backend on 8000
- Frontend on 3000

Model artifacts under `artifacts/models/phase6_selected/` must be present in the build context.
