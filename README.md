# ComplaintIQ

Classifies consumer-complaint narratives from the CFPB database into a **Product** (9 classes) and an **Issue group** (32 groups). Final-year project, *Machine learning in production*.

Production URL: https://co-aa894e4e900e484d929099ab2f76db14.ecs.us-east-1.on.aws (AWS ECS Express Mode, HTTPS; `GET /model-info` shows which model version it serves)

Sample inputs for trying the service: [`sample_inputs.md`](sample_inputs.md).

## How the pieces fit together

| Part | Technology | Where |
|---|---|---|
| Data versioning | DVC with an Azure Blob Storage remote (`myazure`); Git tags `dataset-v1`, `dataset-v2` | `dvc.yaml`, `dvc.lock`, `.dvc/config` |
| Experiment tracking and model registry | MLflow on DagsHub; registered model `complaintiq-model` (production) and `complaintiq-model-staging` (demonstration), alias `champion` | `src/tracking`, `src/registry` |
| Training and promotion rules | scikit-learn (TF-IDF + logistic regression), rule files in `configs/` | `src/training`, `src/registry`, `configs/` |
| Web API | FastAPI, loads the model the `champion` alias points to | `app/` |
| Web UI | React + Vite, built into the Docker image and served by the API at `/` | `frontend/` |
| Automation | GitHub Actions | `.github/workflows/` |
| Hosting | AWS ECS Express Mode (Fargate) behind an Application Load Balancer; image in Amazon ECR; secrets in AWS Parameter Store | `.github/workflows/deploy.yml`, `DEPLOYMENT.md` section 8 |
| Monitoring and logging | structlog JSON logs, Prometheus metrics, Grafana dashboard and email alerts (Mailtrap). The app part (logs, `/metrics`, request id) runs in production; Prometheus and Grafana run locally with Docker Compose | `app/main.py`, `src/monitoring/`, `docker-compose.yml`, `monitoring/`, `MONITORING.md` |

Data sources, versions and split design: [`ml/README_data.md`](ml/README_data.md). Metrics, quality gates and the evidence for the production model: [`ml/README_experiments.md`](ml/README_experiments.md). Deployment, twelve-factor mapping and the demonstration evidence: [`DEPLOYMENT.md`](DEPLOYMENT.md). Logging, metrics, drift and alerting: [`MONITORING.md`](MONITORING.md).

## Branch flow
feature/* -> dev -> staging -> main

1. Create a short-lived `feature/*` branch **from `dev`**.
2. Open a reviewed pull request into `dev`.
3. Promote integrated changes with a pull request from `dev` to `staging`, then from `staging` to `main`.
4. Merge with **"Create a merge commit"** (not squash), so the long-lived branches never diverge.

`dev`, `staging` and `main` are protected: changes only arrive through a pull request with one approval, and force pushes and branch deletion are blocked. Required status checks: `quality-and-tests`, `frontend-quality` and `container-smoke-test`. <!-- TODO before submission: confirm all three are required on dev, staging and main -->

## Workflows and their triggers

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | every push, every pull request, manual | `quality-and-tests`: install, DVC pull, Ruff, pytest, Docker build. `frontend-quality`: `npm ci`, lint, production build. `container-smoke-test`: builds the image and starts it with an offline synthetic test model (no DagsHub credentials), then checks readiness, that the approved `champion` is served although a newer `candidate` exists, a real prediction, `/admin/reload` and that the frontend is served |
| `staging.yml` | push to `staging` (every merge into it), manual | Builds the release candidate image tagged with the commit SHA and runs the same container smoke test |
| `ct.yml` (continuous training) | manual (`workflow_dispatch`) | Inputs: `dataset_version` (v1 or v2), `smoke_test` (default true), `model_name` (`complaintiq-model` or `complaintiq-model-staging`), `rule_file` (production or staging promotion rule). Pulls the selected dataset from Azure, validates it, scores the champion, applies the retrain rule, trains a candidate, compares both on the same chronological holdout, promotes or retains, logs the decision in MLflow, then verifies the live app (production model only) |
| `rollback.yml` | manual (`workflow_dispatch`) | Inputs: `model_name` and optional `target_version`. Empty target swaps back to the previous champion; a number restores that exact version. Then verifies the live app (production model only) |
| `deploy.yml` | push to `main`, manual | Builds the image, runs the offline container smoke test, publishes it to Amazon ECR tagged with the commit SHA (login through GitHub OIDC, no stored AWS keys), updates the ECS Express Mode service, waits for the rollout to finish, then runs a live smoke test against `APP_URL`: ready, the registry's champion version, a real prediction |

The live-app checks in `ct.yml` and `rollback.yml` run against `APP_URL` with the secret `ADMIN_TOKEN` and skip with a notice if either is not set. They have been run against the live service (see `DEPLOYMENT.md` section 7).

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

Run the frontend in development mode (calls `http://localhost:8000`):

```bash
cd frontend
npm ci
npm run dev        # also: npm run lint, npm run build
```

Run everything in Docker. The image contains the API and the built web UI, and the model takes about 40 seconds to download, so wait before the first request:

```bash
docker build -t complaintiq .
docker run --rm -p 8000:8000 --env-file .env complaintiq
# open http://localhost:8000
```

Run the offline container smoke test (needs Docker and bash; no MLflow account):

```bash
bash scripts/container_smoke_test.sh complaintiq
```

## Monitoring (local stack)

Needs Docker and a `.env` (see `.env.example`; SMTP values are only needed for alert emails).

docker compose up -d --build
# API http://localhost:8000, Prometheus http://localhost:9090, Grafana http://localhost:3000
python scripts/replay.py --dataset-version v1 --split train --shuffle --limit 100

Production runs the same image and exposes `GET /metrics` and JSON logs (CloudWatch group `/ecs/complaintiq`). Prometheus, Grafana and the alert rules are not deployed there. Details and evidence: [`MONITORING.md`](MONITORING.md).

## Configuration

Everything is configured through environment variables. Copy [`.env.example`](.env.example) to `.env` and fill it in; real values are never committed.

| Variable | Purpose |
|---|---|
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Shared MLflow server and registry (DagsHub). Without the URI, a local SQLite file is used |
| `ADMIN_TOKEN` | Protects `POST /admin/reload`. If unset, the endpoint is disabled (404) |
| `PORT` | Port the server listens on (default 8000) |
| `VITE_API_URL` | Frontend build setting. A production build calls the server that served the page; set this only to point the UI at a different API |

GitHub Actions uses the secrets `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, `AZURE_STORAGE_SAS_TOKEN` and `ADMIN_TOKEN`, and the repository variables `APP_URL` (the live service URL) and `AWS_ROLE_ARN` (the role GitHub assumes through OIDC).

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | The web UI |
| `GET /health` | The process is alive |
| `GET /ready` | 200 only after the champion model has loaded and passed a test prediction, otherwise 503 |
| `GET /model-info` | Model name, loaded registry version, alias and dataset version (also shown in the UI) |
| `POST /predict` | Body `{"text": "..."}` (1 to 10,000 characters); returns Product, Issue group, their confidences and the top-3 Issue groups |
| `POST /admin/reload` | Header `X-Admin-Token`; re-resolves the `champion` alias and reloads the model without a restart. A failed reload keeps the previous model serving; a second reload while one is running gets 409 |
|`GET /metrics` | Prometheus metrics|