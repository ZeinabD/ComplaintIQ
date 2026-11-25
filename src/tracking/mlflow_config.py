
from pathlib import Path

import mlflow


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Local MLflow storage
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# Configure tracking
mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

# Experiments
PRODUCT_EXPERIMENT = "ComplaintIQ - Product Classification"
ISSUE_EXPERIMENT = "ComplaintIQ - Issue Classification"


def create_experiments():
    experiments = [
        PRODUCT_EXPERIMENT,
        ISSUE_EXPERIMENT,
    ]

    for name in experiments:
        experiment = mlflow.get_experiment_by_name(name)

        if experiment is None:
            mlflow.create_experiment(
                name=name,
                artifact_location=ARTIFACT_DIR.as_uri()
            )
            print(f"Created experiment: {name}")
        else:
            print(f"Experiment already exists: {name}")


if __name__ == "__main__":
    create_experiments()
