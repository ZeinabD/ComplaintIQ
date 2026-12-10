# Logging, monitoring and alerting

This document describes how the ComplaintIQ API is observed: what it logs, which numbers it exposes, how drift is measured, the dashboard, the five email alerts, and how a model rollback shows up.
Everything on the monitoring stack was run locally with Docker Compose against the real DagsHub registry. The production service on AWS runs the same image (JSON logs and `/metrics` included); Prometheus, Grafana and the alerts are not deployed there (see sections 9 and 11).

## 1. How the pieces fit

```
API (/metrics, JSON logs) -> Prometheus (scrapes every 5 s) -> Grafana (dashboard + alert rules) -> email (Mailtrap sandbox)
```

Start everything from the repository root (needs a `.env` with the DagsHub values and the Mailtrap SMTP values; see `.env.example`):

```
docker compose up --build -d
```

| Service | Address |
|---|---|
| API and web page | http://localhost:8000 |
| Prometheus | http://localhost:9090 (Status, Targets: `api` is UP) |
| Grafana | http://localhost:3000 |

Code: `app/main.py` (middleware and endpoints), `src/monitoring/` (logging, metrics, drift), `scripts/build_drift_profile.py`, `scripts/replay.py`. Configuration: `docker-compose.yml`, `monitoring/prometheus.yml`, `monitoring/grafana-datasource.yml`, `monitoring/dashboard.json`.

## 2. Structured logging

Every line the application writes is one JSON object on standard output. The level comes from `LOG_LEVEL` (default INFO). Uvicorn's and MLflow's own lines are not JSON, which is expected.

| Event | When | Fields |
|---|---|---|
| `model_loading`, `model_loaded` | start-up and every reload | model_version, dataset_version, drift_profile_found |
| `request` | every request | method, path, status, duration_ms, request_id |
| `prediction_made` | every prediction | model_version, product, product_confidence, issue_group, issue_group_confidence, latency_ms, text_length, word_count, request_id |
| `drift_checked` | every 100 predictions | the three drift values, the threshold, the list of drifting features |

Rules that the code and its tests enforce:

- **The complaint text is never logged**, only its length and word count. A test sends a text containing an account number and checks it does not appear in the output.
- **Request ID.** The `X-Request-ID` header is used, or one is generated. Every log line of the request carries it, and the response returns it in the same header.
- **Levels.** A 5xx response is logged at `error`, a 4xx at `warning`. Calls to `/health`, `/ready` and `/metrics` are logged only at DEBUG, so the health check and the Prometheus scrape do not drown real traffic.
- A failure in the monitoring code itself (for example a missing drift profile) is logged and never turns a good prediction into an error.

Docker keeps at most 3 log files of 10 MB per container (`docker-compose.yml`).

### Searching the logs

Run in Git Bash (needs `jq`). `fromjson?` skips the lines that are not JSON.

```
# only errors
docker compose logs api --no-log-prefix | jq -R -c 'fromjson? | select(.level == "error")'

# every line of one request
docker compose logs api --no-log-prefix | jq -R -c 'fromjson? | select(.request_id == "<request id>")'

# predictions per model version
docker compose logs api --no-log-prefix | jq -R -r 'fromjson? | select(.event=="prediction_made") | .model_version' | sort | uniq -c
```

## 3. Metrics (`GET /metrics`)

| Metric | Type | Labels |
|---|---|---|
| `http_requests_total` | counter | method, path, status |
| `http_request_duration_seconds` | histogram | path |
| `predictions_total` | counter | prediction (the predicted Product), model_version |
| `model_info` | gauge, always 1 | model_version |
| `feature_drift` | gauge | feature |

The `path` label uses only known paths. The frontend files are grouped as `other` and the API documentation as `docs`, so the number of label values stays small. `model_info` and `feature_drift` are reset each time a model is loaded.

## 4. Drift

**What it means here.** The model learned from complaints of a certain shape. Drift means the complaints arriving in production stop looking like the training ones. The model keeps answering without errors, so nobody would notice otherwise.

**What is measured.** Over the last 500 predictions, recalculated every 100, compared with the training rows of the dataset version the loaded model was trained on:

| Feature | Meaning |
|---|---|
| `text_length` | characters in the complaint |
| `word_count` | words in the complaint |
| `product_share` | the mix of predicted Products |

Each comparison is a Population Stability Index (PSI): 0 means identical, and 0.20 or more is the usual line for a significant shift (`DRIFT_THRESHOLD` in `src/monitoring/drift.py`). A predicted Product that does not exist in the training data counts in a separate "other" bucket.

**The reference profile.** `scripts/build_drift_profile.py --dataset-version v1` (and `v2`) reads the processed data, keeps the rows of the training split (281,128 rows, 9 Products), and saves the bin edges and shares to `src/monitoring/profiles/drift_profile_<version>.json`. The API picks the file that matches the `dataset_version` of the model it has loaded, so **drift follows a rollback automatically**. If no profile exists, the API still works and simply publishes no drift values.

**Baseline.** On 500 normal requests (shuffled training rows) the values were 0.011 (`text_length`), 0.007 (`word_count`) and 0.037 (`product_share`), far below 0.20.

**Limits of this measure.** It watches the inputs and the predicted classes. Without true labels it cannot show that accuracy has fallen. A drift alert means "investigate", never "retrain automatically".

## 5. Dashboard

`monitoring/dashboard.json` (import it in Grafana with Dashboards, New, Import). Six panels, the request panels filtered on `path="/predict"` because Prometheus's own visits to `/metrics` count as requests too:

1. Requests per second
2. Share of requests that failed (5xx), in %
3. 95th percentile latency
4. Predictions per class
5. Drift per feature, with a threshold line at 0.20
6. The model version currently served

## 6. Email alerts

Grafana sends mail through a Mailtrap sandbox inbox, which catches the emails on the Mailtrap website instead of delivering them. Each rule has a short summary; on the error-rate and drift rules the "no data" state is set to Normal, so that restarting the API does not send "no data" emails.

| Rule | Condition | Pending | Severity | Repeat |
|---|---|---|---|---|
| API down | `up{job="api"}` below 1 | 1 minute | critical | 1 h |
| High error rate | 5xx share of `/predict` above 5 % over 2 minutes | 1 minute | critical | 1 h |
| No model loaded | `sum(model_info) or vector(0)` below 1 | 2 minutes | critical | 1 h |
| High latency | 95th percentile of `/predict` above 1 second over 5 minutes | 5 minutes | warning | 12 h |
| Data drift | any `feature_drift` above 0.20; the summary says to investigate and not to retrain automatically | 2 minutes | warning | 12 h |

Every rule carries a `severity` label and a runbook in its description (what it means, what to check, what to do); the playbook in section 11 is the longer version. Critical alerts repeat every hour and warnings every 12 hours. Notifications go straight to one email contact point; routing by label through the notification policy tree is possible but was not set up.

How each alert was triggered:

1. **API down:** `docker compose stop api`, then `docker compose start api`.
2. **High error rate:** the application cannot be made to fail with bad input, because invalid input gives 422, which is a client error, not a 5xx. The API was started with a wrong DagsHub password instead. It starts, cannot load the model, reports not ready, and answers every `/predict` with 503. Then `python scripts/replay.py --dataset-version v1 --limit 1200 --rate 5`. Afterwards the correct password was restored.
3. **Data drift:** a synthetic stress test, so that the trigger is clear and repeatable: every complaint cut to its first 8 words (`--truncate-words 8`). After the alert, normal traffic was replayed so the drift fell back below 0.20. (The chronological holdout, `--split holdout`, can be replayed too, but was not used for the alert.)
4. **High latency:** the threshold was temporarily lowered to 0.005 s, then `python scripts/replay.py --dataset-version v1 --split train --shuffle --limit 900 --rate 5` pushed the 95th percentile above it. The `[FIRING:1]` email arrived, and the threshold was then restored to 1 s.
5. **No model loaded:** the API was started with a wrong DagsHub password (set only for that shell, never written to a file), so no model loaded and `model_info` disappeared. The correct password was restored afterwards.

Each alert was seen going Normal, Pending, Firing in Grafana and produced a `[FIRING:1]` email in the Mailtrap inbox.

## 7. Rollback and watch

The ComplaintIQ Rollback workflow was used to move the production champion from version 3 to version 4 and back. This was done with the earlier version of the workflow, which accepted a target version. The workflow has since been tightened: it restores only the previous champion, removes that alias afterwards, and refuses a second rollback, so version 4, which was never approved (+0.0021 against the required +0.005), can no longer be restored. The evidence below still shows how monitoring made a model change visible.

1. Champion before: version 3 (dataset v1).
2. Rollback workflow with target_version 4 (earlier version of the workflow); the local API was restarted and loaded version 4 with the dataset v2 profile.
3. 100 requests from the v2 training split were all served by version 4. The dashboard's model-version panel showed 4, and `predictions_total` counted under `model_version="4"`.
4. Rollback workflow with `target_version` 3(earlier version of the workflow); local API restarted. Version 3 served again, and the production URL's `/model-info` showed version 3.

The log shows the change, one `model_loaded` line per load, in time order:

```
{"model_version":"4","dataset_version":"v2","drift_profile_found":true,"event":"model_loaded",... "timestamp":"2026-12-08T09:23:19Z"}
{"model_version":"3","dataset_version":"v1","drift_profile_found":true,"event":"model_loaded",... "timestamp":"2026-12-08T09:40:23Z"}
```

In Grafana, the query `model_info` over the period shows the series for version 3, then 4, then 3 again.

## 8. Problems met

- **Docker DNS.** Inside Docker Desktop on the development computer, name lookups failed intermittently ("Temporary failure in name resolution"), first for DagsHub and then for the Mailtrap SMTP host, which delayed a `[RESOLVED]` email: Grafana logged the failed sends and retried every 5 minutes. The API behaved as designed: it started, reported not ready (503) instead of crashing, and became ready once the lookup worked. The workaround is local only (`dns:` and `extra_hosts:` entries in an uncommitted `docker-compose.override.yml`). A pinned address in `extra_hosts` later went stale and caused connection timeouts to Mailtrap until it was corrected.
- **Port clashes.** Ports 8000, 9090 and 3000 were already used by containers from an earlier exercise and had to be stopped first.
- **Mailtrap.** The sandbox does not deliver to real mailboxes; emails appear only in the Mailtrap inbox.
- **Replay timeout.** One prediction stalled for about 11 seconds during the latency test and the replay script's 10-second timeout stopped it; the test was re-run.

## 9. What to do when an alert fires

| Alert | Likely cause | First checks | Action |
|---|---|---|---|
| API down | Container stopped or crashed | `docker compose ps`, `docker compose logs api` | Restart the container. If it will not start, check the credentials and network |
| No model loaded | Registry unreachable, or no champion alias | `GET /ready` returns 503; look for `champion_load_failed` in the logs | Fix the credentials or network, then restart the API or call `/admin/reload` |
| High error rate | Model cannot predict, or a bad model was promoted | Error lines in the logs (`level == "error"`), `GET /model-info` | If a recent promotion is the cause, run the rollback workflow to the previous version |
| High latency | Overloaded host or very large inputs | The latency and request panels, `text_length` in the logs | Reduce the load or investigate the inputs |
| Data drift | Real change in the complaints, or unusual test traffic | Which feature drifted (dashboard), whether it is real traffic, the `drift_checked` log lines | Investigate first. If the shift is real and persistent, create a new dataset version and run the continuous-training workflow; its promotion rule decides whether the new model replaces the champion. If the new model misbehaves, run the rollback workflow |

An alert never starts retraining by itself. Retraining and promotion stay a human decision with a recorded rule, as described in `DEPLOYMENT.md` (sections 4 and 5).

## 10. Where it runs, and production logs

| Part | Local (Docker Compose) | Production (AWS ECS) |
|---|---|---|
| JSON logs, `X-Request-ID` | yes (`docker compose logs api`) | yes, in CloudWatch, log group `/ecs/complaintiq` |
| `GET /metrics` | yes | yes (version 3 served) |
| Prometheus, Grafana dashboard, alert rules, Mailtrap | yes | no |

On 8 December 2026 the production logs were read in CloudWatch: a `prediction_made` JSON line (model version, product, confidences, `latency_ms`, `text_length`, `word_count`, `request_id`, no complaint text) appeared after a prediction made through the live web page. Uvicorn's own plain-text access lines (the load balancer's `/health` checks) also appear there, because the production start command does not pass `--no-access-log`; they are harmless and were left as they are.
