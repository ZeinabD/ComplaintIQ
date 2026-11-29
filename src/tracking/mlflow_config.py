"""MLflow configuration for ComplaintIQ.

One code path for every environment (twelve-factor: config comes from the environment):

* ``MLFLOW_TRACKING_URI`` set      -> use it (DagsHub, CI, deployed app).
                                     For http(s) servers also set MLFLOW_TRACKING_USERNAME
                                     and MLFLOW_TRACKING_PASSWORD (your access token).
* ``MLFLOW_TRACKING_URI`` not set  -> local SQLite database ``mlflow.db`` in the project root.

Call ``configure_mlflow()`` once at the start of a script. Importing this module has no
side effects. Run ``python src/tracking/mlflow_config.py`` to create the two experiments.
"""
from __future__ import annotations

import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Local MLflow storage (used only when MLFLOW_TRACKING_URI is not set)
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"
LOCAL_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

# Experiments
PRODUCT_EXPERIMENT = "ComplaintIQ - Product Classification"
ISSUE_EXPERIMENT = "ComplaintIQ - Issue Classification"
COMBINED_EXPERIMENT = "ComplaintIQ - Combined Model"


def get_tracking_uri() -> str:
    """The tracking URI from the environment, or the local database."""
    return os.environ.get("MLFLOW_TRACKING_URI") or LOCAL_TRACKING_URI


def is_remote(uri: str | None = None) -> bool:
    return (uri or get_tracking_uri()).lower().startswith(("http://", "https://"))


def configure_mlflow() -> str:
    """Point MLflow at the right server and return the URI (never any credentials)."""
    import mlflow

    uri = get_tracking_uri()
    if is_remote(uri):
        missing = [
            name for name in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
            if not os.environ.get(name)
        ]
        if missing:
            raise RuntimeError(
                f"MLFLOW_TRACKING_URI points to a remote server but {', '.join(missing)} "
                "is not set. Set your DagsHub username and access token first."
            )
    else:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    return uri


def create_experiments() -> None:
    import mlflow

    uri = configure_mlflow()
    print("Tracking URI:", uri)
    for name in (PRODUCT_EXPERIMENT, ISSUE_EXPERIMENT, COMBINED_EXPERIMENT):
        if mlflow.get_experiment_by_name(name) is None:
            if is_remote(uri):
                mlflow.create_experiment(name=name)  # the server chooses the artifact store
            else:
                mlflow.create_experiment(name=name, artifact_location=ARTIFACT_DIR.as_uri())
            print(f"Created experiment: {name}")
        else:
            print(f"Experiment already exists: {name}")


if __name__ == "__main__":
    create_experiments()
