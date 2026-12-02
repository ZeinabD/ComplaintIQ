# Deployment and operations

This document explains how ComplaintIQ is packaged, configured and released, how each GitHub Actions job is triggered, and how a deployment or a model change is reproduced and undone. Parts that are not built yet are marked **TODO** and are also listed as "planned" in the README.

## 1. Release flow and what each branch triggers

| Event | Job | Required outcome | Status |
|---|---|---|---|
| Pull request into `dev`, `staging` or `main` | `ci.yml`: Ruff, tests, Docker build, frontend lint and build | All checks green before merge | Working |
| Pull request into `dev`, `staging` or `main` | Container smoke test: start the built image with a test model and call it | Image starts, `/ready` is 200, a prediction works | **TODO** |
| Merge to `staging` | Validate the release candidate in a container started by Actions | Container healthy and smoke test passes | **TODO** |
| Merge to `main` | Build or select the verified image tagged with the commit SHA, deploy to the hosting platform, wait for readiness, HTTP smoke test on the live URL (real prediction, expected model version) | Live URL serves the approved model | **TODO** (hosting platform not chosen yet) |
| Manual | `ct.yml`: continuous training | See section 4 | Smoke mode and a full v1 run verified |
| Manual | `rollback.yml`: restore an approved model version | See section 5 | Written, not yet run |

## 2. Twelve-factor mapping

| Factor | How ComplaintIQ implements it |
|---|---|
| 1. Codebase | One GitHub repository holds code, tests, documentation and workflow definitions. Branch flow: `feature/*`, `dev`, `staging`, `main` |
| 2. Dependencies | Declared and pinned: `requirements-docker.txt` (serving), `requirements-ci.txt` (tests and lint), `requirements.txt` (training and DVC), `frontend/package-lock.json`. The image installs only what it declares |
| 3. Config | Everything that differs between environments is an environment variable: `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, `ADMIN_TOKEN`, `PORT`. Secrets live in GitHub Actions secrets and in the hosting platform, never in Git or the image. `.env.example` lists the names with placeholders |
| 4. Backing services | DagsHub MLflow (tracking and model registry) and Azure Blob Storage (DVC data) are attached resources addressed by URL and credentials. Swapping one means changing configuration, not code |
| 5. Build, release, run | Build: Docker image from the `Dockerfile`. Release: the image combined with environment configuration. Run: the container. Images are identified by commit SHA (**TODO** with the deploy workflow). The model is not part of the image: it is fetched from the registry at start-up |
| 6. Processes | The API is stateless. The only state is the model held in memory, which is re-fetched from the registry on start or reload. Nothing is written to local disk |
| 7. Port binding | The app is self-contained and serves HTTP on the port in `PORT` (default 8000). Tested: `PORT=9000` made Uvicorn listen on 9000 |
| 8. Concurrency | Scale out by running more identical containers. Each container loads its own copy of the model. **TODO:** state the instance limits of the chosen platform |
| 9. Disposability | Start-up takes about 40 seconds because the model is downloaded, so the container reports ready only after loading, and the platform must allow a generous start-up time (at least 120 seconds). A failed reload keeps the previous model serving. The process can be stopped at any time because it holds no state |
| 10. Dev/prod parity | The same Dockerfile runs locally, in CI and in production, with the same pinned dependencies and the same registry. A staging stage validates a release candidate before `main` (**TODO**). A local run without `MLFLOW_TRACKING_URI` falls back to a local MLflow store, which is for development only |
| 11. Logs | Logs go to standard output and standard error and are collected by Docker, Actions or the platform. Only request outcomes and model versions are logged, never complaint text |
| 12. Admin processes | One-off tasks run as the same code and environment: continuous training (`ct.yml`), rollback (`rollback.yml`), `python -m src.registry.registry_ops ...`, `dvc pull`. `POST /admin/reload` is protected by `ADMIN_TOKEN` and is disabled when the token is unset |

## 3. How a deployment is reproduced

Locally (works today):

1. `docker build -t complaintiq .`
2. `docker run --rm -p 8000:8000 --env-file .env complaintiq` (copy `.env.example` to `.env` first and fill in the MLflow variables)
3. Wait about 40 seconds, then check `GET /ready` (200) and `GET /model-info` (shows the loaded version).

Production: **TODO.** To be filled in once the hosting platform is chosen: platform, service name, required secrets, deploy trigger, image tag format, readiness wait and the live smoke test.

## 4. Model changes: continuous training

`ct.yml` is started by hand with a dataset version. It validates the data, scores the current champion, applies the retraining rule, trains a candidate, compares both on the same chronological holdout, and either promotes the candidate (moves the `champion` alias) or keeps the champion. The decision and reasons are logged in MLflow. Afterwards the workflow asks the live app to reload and checks that it serves the final champion. These checks are skipped with a notice while `APP_URL` and `ADMIN_TOKEN` are not configured.

## 5. Rollback

`rollback.yml` is started by hand. With no input it swaps `champion` and `previous_champion`; with `target_version` it restores that exact registry version. It then asks the live app to reload and verifies the version with `/model-info` and a real prediction. The same can be done from a terminal with `python -m src.registry.registry_ops rollback` or `promote --version N`.

## 6. What happens if the app is not ready after a model change

- **Reload fails** (registry unreachable, bad model file, wrong output format): `POST /admin/reload` returns 503 and the previously loaded model keeps serving. `/ready` stays 200 and `/model-info` still shows the old version.
- **The live check then fails** because the served version differs from the expected one. If a promotion has just happened in `ct.yml`, the next step switches the `champion` alias back to the previous version, verifies it, and the run still ends red with an error message. (Not yet exercised against a live app.)
- **A new container starts while no champion exists or the model cannot be loaded:** the app starts anyway but reports not ready (`/ready` returns 503), so a platform that checks readiness never routes traffic to it.
- **Known gap:** if the automatic restore runs, the decision already logged in MLflow still says the candidate was promoted, although the registry has been restored. The run page shows the restore.