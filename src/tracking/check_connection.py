"""Write one tiny run to the configured MLflow server to prove the setup works.

    python -m src.tracking.check_connection

For DagsHub, set MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and
MLFLOW_TRACKING_PASSWORD first (see mlflow_config.py). Then open the Experiments tab
of the DagsHub repository: a run called "connection-test" should be listed.
"""
from __future__ import annotations

import mlflow

from src.tracking.mlflow_config import configure_mlflow


def main() -> int:
    uri = configure_mlflow()
    print("Tracking URI:", uri)
    mlflow.set_experiment("connection-test")
    with mlflow.start_run(run_name="connection-test") as run:
        mlflow.log_param("check", "ok")
        mlflow.log_metric("answer", 42)
    print(f"OK: wrote run {run.info.run_id} to {uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
