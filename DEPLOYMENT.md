# Deployment and operations

This document explains how ComplaintIQ is packaged, configured and released, how each GitHub Actions job is triggered, how a deployment or a model change is reproduced and undone, and the evidence for the continuous-training demonstration. Parts that are not built yet are marked **TODO**.

## 1. Release flow and what each branch triggers

| Event | Job | Required outcome | Status |
|---|---|---|---|
| Pull request into `dev`, `staging` or `main` (also every push) | `ci.yml` job `quality-and-tests`: Ruff, tests, Docker build | Green before merge | Working |
| Same | `ci.yml` job `frontend-quality`: lint and production build | Green before merge | Working |
| Same | `ci.yml` job `container-smoke-test`: start the built image with an offline synthetic test model and call it | Image starts, the approved `champion` is served although a newer `candidate` exists, a prediction works, `/admin/reload` works, the frontend is served | Working |
| Merge to `staging` | `staging.yml`: build the release candidate image tagged with the commit SHA and run the same smoke test in a container started by Actions | Smoke test passes | Working |
| Merge to `main` | `deploy.yml`: build the image, run the offline smoke test, publish it to Amazon ECR tagged with the commit SHA, update the ECS Express Mode service, wait for the rollout, then a live smoke test on the HTTPS URL (ready, the registry's champion version, a real prediction) | Live URL serves the approved model | Working (verified from the feature branch before the merge to `main`) |
| Manual | `ct.yml`: continuous training | See section 4 | Working (demonstrated, section 7) |
| Manual | `rollback.yml`: restore an approved model version | See section 5 | Working, including the live-app check (demonstrated, section 7) |

The smoke test is the same script in both places (`scripts/container_smoke_test.sh`). The test model is built inside the container by `scripts/make_test_model.py` and registered in a local MLflow store, so no DagsHub account or secret is needed. It refuses to run against a remote MLflow server.

## 2. Twelve-factor mapping

| Factor | How ComplaintIQ implements it |
|---|---|
| 1. Codebase | One GitHub repository holds code, tests, documentation and workflow definitions. Branch flow: `feature/*`, `dev`, `staging`, `main` |
| 2. Dependencies | Declared and pinned: `requirements-docker.txt` (serving), `requirements-ci.txt` (tests and lint), `requirements.txt` (training and DVC), `frontend/package-lock.json`. The image installs only what it declares |
| 3. Config | Everything that differs between environments is an environment variable: `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, `ADMIN_TOKEN`, `PORT`. Secrets live in GitHub Actions secrets and in the hosting platform, never in Git or the image. `.env.example` lists the names with placeholders. Training settings live in versioned files under `configs/` |
| 4. Backing services | DagsHub MLflow (tracking and model registry) and Azure Blob Storage (DVC data) are attached resources addressed by URL and credentials. Swapping one means changing configuration, not code |
| 5. Build, release, run | Build: Docker image from the `Dockerfile` (a Node stage builds the frontend, the final image is Python only). Release: the image combined with environment configuration. Run: the container. Staging and production images are tagged with the full commit SHA (Amazon ECR for production); the deploy always names the commit-tagged image, never `latest`. The model is not part of the image: it is fetched from the registry at start-up |
| 6. Processes | The API is stateless. No application state is stored on disk; the only state is the model held in memory, which is re-fetched from the registry on start or reload (MLflow may use a temporary folder while loading it) |
| 7. Port binding | The app is self-contained and serves HTTP on the port in `PORT` (default 8000). Tested: `PORT=9000` made Uvicorn listen on 9000 |
| 8. Concurrency | Scale out by running more identical containers; each loads its own copy of the model (about 276 MiB of memory measured after loading, peak during loading not measured). Only one reload runs at a time per container (a second gets 409). On AWS the service is pinned to one task (minimum and maximum 1; 0.5 vCPU, 1 GB), because `/admin/reload` reaches only one container, so two tasks could serve different model versions. |
| 9. Disposability | Start-up takes about 40 to 45 seconds because the model is downloaded, so the container reports ready only after loading, and the platform must allow a generous start-up time (at least 120 seconds). A failed reload keeps the previous model serving. The process holds no state and can be stopped at any time |
| 10. Dev/prod parity | The same Dockerfile runs locally, in CI, in staging validation and in production, with the same pinned dependencies and the same registry code. Difference to know about: the CI and staging containers load a small synthetic test model from a local MLflow store, while production loads the registry champion from DagsHub |
| 11. Logs | Logs go to standard output and standard error and are collected by Docker, Actions or the platform. Only request outcomes and model versions are logged, never complaint text |
| 12. Admin processes | One-off tasks run as the same code and environment: continuous training (`ct.yml`), rollback (`rollback.yml`), `python -m src.registry.registry_ops ...`, `dvc pull`. `POST /admin/reload` is protected by `ADMIN_TOKEN` and is disabled when the token is unset |

## 3. How a deployment is reproduced

Locally (works today):

1. `docker build -t complaintiq .` (builds the frontend and the API image)
2. `docker run --rm -p 8000:8000 --env-file .env complaintiq` (copy `.env.example` to `.env` and fill in the MLflow variables first)
3. Wait about 40 to 45 seconds, then check `GET /ready` (200) and `GET /model-info` (shows the loaded version), and open `http://localhost:8000`.

Offline, without any account: `bash scripts/container_smoke_test.sh complaintiq` (needs Docker and bash).

Production (AWS ECS Express Mode, see section 8): a merge to `main` starts `deploy.yml`, which builds and tests the image, publishes it to ECR tagged with the commit SHA, updates the service, waits for the rollout and runs the live smoke test. By hand: run **ComplaintIQ Deploy** from the Actions tab (it needs the repository variables `APP_URL` and `AWS_ROLE_ARN`), or update the service in the ECS console with the image tag of the commit, then check `GET <APP_URL>/ready` and `GET <APP_URL>/model-info`. To change the model without a deploy, run **ComplaintIQ CT** or **ComplaintIQ Rollback** (sections 4 and 5); they reload the live app.

## 4. Model changes: continuous training

`ct.yml` is started by hand. Inputs: `dataset_version` (v1 or v2), `smoke_test` (default true: a 3,000-row training run that registers nothing), `model_name` and `rule_file`. The first step stops the run if the production model `complaintiq-model` is combined with any rule other than `configs/promotion_rule.yaml`, or the staging model `complaintiq-model-staging` with any rule other than `configs/promotion_rule_staging.yaml`, so a relaxed rule can never promote the production model.

Steps: validate the release (a failure stops the run before any registry change), inspect the current champion, score it on the validation split, apply the retrain rule, train and register a candidate (alias `candidate`), score champion and candidate on the **same chronological holdout**, apply the promotion rule, promote or retain, log the decision in MLflow, and (production model only) ask the live app to reload and verify it serves the final champion.

Rules (higher `primary_score` is better; `primary_score` is the mean of Product macro-F1 and Issue-group macro-F1):

- **Retrain rule**, in this order: no champion, then train; champion trained on a different dataset version than the selected one, then train; champion score below the quality floor, then train; otherwise keep the champion.
- **Production promotion rule** (`configs/promotion_rule.yaml`): quality floor 0.62, minimum improvement over the champion 0.005, maximum regression of Product macro-F1 0.02. On a first release only the floor and guards apply.
- **Staging rule** (`configs/promotion_rule_staging.yaml`), for the demonstration only: quality floor 0.62, minimum improvement 0.0, maximum regression of Product macro-F1 0.02.

The retrain and promotion scripts always exit successfully and write `retrain=` and `promote=` to the step outputs, so a rejected candidate is a normal, green run with the reason logged. The live check is skipped with a notice while the repository variable `APP_URL` or the secret `ADMIN_TOKEN` is not set. If a promotion succeeds but the live app cannot serve the new version, the workflow switches the alias back to the previous champion, verifies it, and ends red (the live check itself has run against the live app, see section 7; this automatic restore has not been triggered yet).

## 5. Rollback

`rollback.yml` is started by hand with a `model_name` and an optional `target_version`. With no target it swaps `champion` and `previous_champion`; with a target it restores that exact registry version (the replaced version stays registered). It writes a before-and-after summary, then (production model only) asks the live app to reload and verifies the version with `/model-info` and a real prediction. The same can be done from a terminal with `python -m src.registry.registry_ops rollback` or `promote --version N`.

## 6. What happens if the app is not ready after a model change

- **Reload fails** (registry unreachable, bad model file, wrong output format): `POST /admin/reload` returns 503 and the previously loaded model keeps serving. `/ready` stays 200 and `/model-info` still shows the old version.
- **The live check then fails** because the served version differs from the expected one. If a promotion has just happened in `ct.yml`, the next step switches the `champion` alias back to the previous version, verifies it, and the run still ends red with an error message. (The automatic restore has not been triggered yet; a manual live rollback is shown in section 7.)
- **A new container starts while no champion exists or the model cannot be loaded:** the app starts anyway but reports not ready (`/ready` returns 503), so a platform that checks readiness never routes traffic to it.
- **Known gap:** if the automatic restore runs, the decision already logged in MLflow still says the candidate was promoted, although the registry has been restored. The run page shows the restore.

## 7. Demonstration evidence

Training runs on GitHub-hosted runners (4 cores, 15 GB RAM) and takes about 9 to 21 minutes.

| # | Demonstration | Workflow run | Result | Duration (total / training) |
|---|---|---|---|---|
| 1 | Initial release, production model, dataset v1 | [CT run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/46759679841) | No champion, so a baseline was trained. First-release gates passed (holdout `primary_score` 0.6289, floor 0.62). Champion none to version 3 | 24m 40s / 20m 33s |
| 2 | v2 run that retrains, production model, champion retained | [CT run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47117269652) | Champion (trained on v1) differs from the selected dataset v2, so the retrain rule triggered. Candidate version 4: holdout 0.6310 against 0.6289, an improvement of +0.0021, below the required +0.005. Not promoted; champion stays version 3; the reason is logged | 12m 49s / 8m 45s |
| 3 | Initial release, staging model, dataset v1 | [CT run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47190923533) | First release under the staging rule (holdout 0.6289). Champion none to version 1 | 15m 18s / 10m 56s |
| 4 | Promotion, staging model, dataset v2 | [CT run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47210508691) | Retrain triggered by the new dataset version. Candidate version 2: holdout 0.6310 against 0.6289, +0.0021, which passes the staging minimum improvement of 0.0. Promoted; champion 1 to 2 | 13m 25s / 9m 05s |
| 5 | Rollback, staging model | [Rollback run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47217383927) | `target_version` 1: champion 2 to 1. Version 2 stays registered | 1m 07s / none |
| 6 | Live check without a change, production app | [Rollback run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47708260673) | `target_version` 3: champion 3 to 3. The live app was reloaded through `/admin/reload` with the GitHub copy of the admin token and verified: version 3 and a real prediction | not recorded |
| 7 | Live refresh, production app | [Rollback run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47708510581) | `target_version` 4: champion 3 to 4. The live app reloaded and served version 4 (dataset v2) with a real prediction. A controlled test of the refresh mechanism with a candidate the production gate had rejected, not a promotion | 1m 10s |
| 8 | Live rollback, production app | [Rollback run](https://github.com/ZeinabD/ComplaintIQ/actions/runs/47709193830) | Empty target: champion 4 to 3. The live app reloaded and served version 3 (dataset v1) with a real prediction | not recorded |

Notes:

- The promotion and rollback were demonstrated on a separate staging model name with a relaxed rule, as the course brief allows. The production model and the production promotion rule were not changed: the production gate (+0.005) was fixed before any holdout result was seen, and the v2 candidate missed it.
- The same data, settings and seed gave identical holdout scores in the production and staging runs (0.6289 for the v1 model, 0.6310 for the v2 model), which supports reproducibility.
- Both models scored lower on the chronological holdout (newer data) than on the validation split.
- **The live part** (the deployed app reloading a different model, and a live rollback, each verified with a real prediction on the public URL) is shown in rows 6 to 8. Row 7 used version 4 only to test the mechanism; the final state is the approved version 3.


## 8. Hosting on AWS

**Where it runs.** AWS ECS Express Mode (Fargate), region `us-east-1`, cluster `default`, service `complaintiq`. Express Mode creates the Application Load Balancer, the HTTPS certificate, the target group, the security groups, auto scaling and a rollback alarm. Public URL: https://co-aa894e4e900e484d929099ab2f76db14.ecs.us-east-1.on.aws

**Why AWS.** Azure Container Apps was the first choice, but Microsoft's student verification does not recognise the Lebanese University e-mail domain, so we could not create a subscription. Google Cloud Run needs a billing account with a card, Render's free tier sleeps after 15 idle minutes and has very little CPU for a 45-second model load, and Hugging Face Docker Spaces need a paid plan. A new AWS account on the Free plan came with credits that cover ECS, load balancing, CloudWatch and ECR.

**Image.** The private ECR repository `complaintiq` holds one image per deployed commit, tagged with the full commit SHA (the digest is printed in the run summary).

**Settings and secrets at run time.** Plain environment variables: `MLFLOW_TRACKING_URI` and `MLFLOW_TRACKING_USERNAME`. Secrets: `MLFLOW_TRACKING_PASSWORD` and `ADMIN_TOKEN` are SecureString parameters in AWS Systems Manager Parameter Store (`/complaintiq/...`); the ECS task execution role may read only those two. The task has no task role because the app calls no AWS API. Nothing secret is in Git, the image or the workflow files.

**How GitHub Actions gets access.** GitHub OIDC: the role `ComplaintIQGitHubActionsECRRole` is assumed with a short-lived token, only from this repository and from the allowed branches, so no AWS access keys are stored. Its policies allow pushing to the one ECR repository and updating the ECS Express service, plus `iam:PassRole` for the two ECS roles. The role ARN is the repository variable `AWS_ROLE_ARN`.

**Sizing.** 0.5 vCPU, 1 GB memory, exactly one task (minimum and maximum 1), container port 8000, health check `/health`. One task on purpose: `POST /admin/reload` reaches only one container, so two tasks could serve different model versions.

**What `deploy.yml` does.** Build the image, run the offline container smoke test, publish to ECR, update the service (the service settings are repeated in the action's inputs, because the action falls back to Express Mode defaults such as port 80 and `/ping` for anything left out), wait until the new rollout has completed, then run the live smoke test with the registry's champion version as the expected version.

**Things that went wrong, and how to recognise them.**

- The GitHub OIDC login failed because this repository sends numeric IDs in the token subject (`repo:ZeinabD@<id>/ComplaintIQ@<id>:ref:...`), so the trust policy must use that form.
- The first ECR push failed with a 403 on the manifest check until the policy also allowed `ecr:BatchGetImage`. A policy edit in the console only counts after it is saved.
- A deployment hung for more than 30 minutes ("unable to assume the role") because `iam:PassRole` named `role/ecsTaskExecutionRole`, while the real roles live under `role/service-role/`. The ECS service events show this error.
- The deploy action requires both role ARNs as inputs.

**Cost and clean-up.** The Free plan credits pay for the running task and the load balancer, so check the Credits page regularly. After the grading, delete the ECS service (which removes the load balancer), the DagsHub token in DagsHub and in Parameter Store, and the ECR images.
