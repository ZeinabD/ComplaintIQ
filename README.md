# ComplaintIQ

Classifies consumer-complaint narratives from the CFPB database into a **Product** (9 classes) and an **Issue group** (32 groups). Final-year project, *Machine learning in production*.

Production URL: _to be added after deployment_ <!-- TODO before submission -->

## How the pieces fit together

| Part | Technology | Where |
|---|---|---|
| Data versioning | DVC with an Azure Blob Storage remote (`myazure`); Git tags `dataset-v1`, `dataset-v2` | `dvc.yaml`, `dvc.lock`, `.dvc/config` |
| Experiment tracking and model registry | MLflow on DagsHub; registered model `complaintiq-model`, alias `champion` | `src/tracking`, `src/registry` |
| Training and promotion rules | scikit-learn (TF-IDF + logistic regression), rule files in `configs/` | `src/training`, `src/registry`, `configs/` |
| Web API | FastAPI, loads the model that the `champion` alias points to | `app/` |
| Web UI | React + Vite | `frontend/` |
| Automation | GitHub Actions | `.github/workflows/` |

Data sources, versions and split design: [`ml/README_data.md`](ml/README_data.md). Metrics, quality gates and the evidence for the production model: [`ml/README_experiments.md`](ml/README_experiments.md).

## Branch flow
feature/* -> dev -> staging -> main

1. Create a short-lived `feature/*` branch **from `dev`**.
2. Open a reviewed pull request into `dev`.
3. Promote integrated changes with a pull request from `dev` to `staging`, then from `staging` to `main`.
4. Merge with **"Create a merge commit"** (not squash), so the long-lived branches never diverge.

`dev`, `staging` and `main` are protected: changes only arrive through a pull request with one approval, and force pushes and branch deletion are blocked. Required status checks: `quality-and-tests` and `frontend-quality`. <!-- TODO before submission: confirm these checks are enabled on all three branches -->

## Workflows and their triggers

| Workflow | Trigger | What it does | Status |
|---|---|---|---|
| `ci.yml` | every push, every pull request, manual | Backend job `quality-and-tests`: install, DVC pull, Ruff, pytest, Docker build. Frontend job `frontend-quality`: `npm ci`, lint, production build | Working |
| `ct.yml` (continuous training) | manual (`workflow_dispatch`) with inputs `dataset_version` (v1 or v2) and `smoke_test` (default true) | Pulls the selected dataset from Azure, validates it, scores the champion, applies the retrain rule, trains a candidate, compares both on the same chronological holdout, promotes or retains, logs the decision in MLflow, then verifies the live app serves the final champion | Smoke mode and a full v1 run verified; v2, promotion and live check pending |
| `rollback.yml` | manual (`workflow_dispatch`) with optional input `target_version` | Empty input: swaps back to the previous champion. A number: restores that exact version. Then verifies the live app serves it | Written, not yet run |
| Staging validation | merge to `staging` | Validate the release candidate in a container started by Actions | Planned |
| Production deploy | merge to `main` | Deploy the verified image, wait for readiness, run an HTTP smoke test with a real prediction | Planned |

## Run it locally

Python 3.12 or 3.13 and Node 22.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-ci.txt
python -m pytest -q
ruff check app src tests scripts
```

Run the API (needs the MLflow variables from the table below):

```bash
uvicorn app.main:app --port 8000
```

Run the frontend:

```bash
cd frontend
npm ci
npm run dev        # also: npm run lint, npm run build
```

Run with Docker (the model takes about 40 seconds to download, so wait before the first request):

```bash
docker build -t complaintiq .
docker run --rm -p 8000:8000 --env-file .env complaintiq
```

## Configuration

Everything is configured through environment variables. Copy [`.env.example`](.env.example) to `.env` and fill it in; real values are never committed.

| Variable | Purpose |
|---|---|
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Shared MLflow server and registry (DagsHub). Without the URI, a local SQLite file is used |
| `ADMIN_TOKEN` | Protects `POST /admin/reload`. If unset, the endpoint is disabled (404) |
| `PORT` | Port the server listens on (default 8000) |
| `VITE_API_URL` | Frontend build setting: base URL of the API (default `http://localhost:8000`) |

GitHub Actions uses the secrets `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, `AZURE_STORAGE_SAS_TOKEN` and `ADMIN_TOKEN`, and the repository variable `APP_URL` (the live service URL).

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | The process is alive |
| `GET /ready` | 200 only after the champion model has loaded and passed a test prediction, otherwise 503 |
| `GET /model-info` | Model name, loaded registry version, alias and dataset version |
| `POST /predict` | Body `{"text": "..."}`; returns Product, Issue group, their confidences and the top-3 Issue groups |
| `POST /admin/reload` | Header `X-Admin-Token`; re-resolves the `champion` alias and reloads the model without a restart. A failed reload keeps the previous model serving |

## Documentation still to come

`DEPLOYMENT.md` (twelve-factor mapping, which branch triggers which job, how to reproduce a deployment, what happens when the app is not ready after a model change).