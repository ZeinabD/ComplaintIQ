"""Record a continuous-training (CT) outcome in MLflow.

The brief asks that the retraining and promotion decision, and the registry versions involved,
are logged for every CT run. The CT workflow calls this at the end:

    python -m src.registry.log_decision --dataset-version v2 \
        --model-name complaintiq-model-staging \
        --retrain retrain.json --decision decision.json \
        --champion-before 1 --candidate-version 2 --champion-after 2 \
        --artifact champion_metrics.json --artifact candidate_metrics.json

--decision is omitted when no candidate was trained (retrain=false).
--model-name identifies the registered model used by this CT run.
The run is written to the "ComplaintIQ - Combined Model" experiment with the
tags run_type=continuous_training and registry.model_name=<selected model>.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def log_ct_decisions(mlflow, dataset_version, retrain=None, decision=None,
                     champion_before=None, candidate_version=None, champion_after=None,
                     artifacts=(), model_name="complaintiq-model"):
    """Log the CT outcome on the active run. `mlflow` is passed in so this can be unit tested."""
    from src.registry.promotion import PromotionDecision
    from src.tracking.reproducibility import log_promotion_decision

    mlflow.set_tag("run_type", "continuous_training")
    mlflow.set_tag("registry.model_name", model_name)
    mlflow.set_tag("dataset_version", dataset_version)
    repo, run_id, server = (os.environ.get(k) for k in ("GITHUB_REPOSITORY", "GITHUB_RUN_ID", "GITHUB_SERVER_URL"))
    if repo and run_id:
        mlflow.set_tag("github_run_url", f"{server or 'https://github.com'}/{repo}/actions/runs/{run_id}")

    if retrain is not None:
        mlflow.set_tag("retrain.decision", "train" if retrain["retrain"] else "skip")
        mlflow.set_tag("retrain.trigger", retrain["trigger"])
        mlflow.set_tag("retrain.reason", "; ".join(retrain["reasons"])[:5000])
        mlflow.log_dict(retrain, "retrain_decision.json")

    if decision is not None:
        log_promotion_decision(
            mlflow, PromotionDecision(**decision),
            champion_version=champion_before, candidate_version=candidate_version,
            new_champion_version=champion_after,
        )
    else:
        mlflow.set_tag("promotion.decision", "not_evaluated")
        mlflow.set_tag("promotion.reason", "no candidate was trained")
        if champion_before is not None:
            mlflow.set_tag("registry.champion_before", str(champion_before))
            mlflow.set_tag("registry.champion_after", str(champion_after if champion_after is not None else champion_before))
    for path in artifacts:
        mlflow.log_artifact(str(path), artifact_path="ct")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-version", required=True)
    ap.add_argument("--model-name", default="complaintiq-model")
    ap.add_argument("--retrain", default="", help="retrain.json from src.registry.retrain_rule")
    ap.add_argument("--decision", default="", help="decision.json from src.registry.promotion")
    ap.add_argument("--champion-before", default=None)
    ap.add_argument("--candidate-version", default=None)
    ap.add_argument("--champion-after", default=None)
    ap.add_argument("--artifact", action="append", default=[])
    args = ap.parse_args(argv)

    import mlflow

    from src.tracking.mlflow_config import (
        COMBINED_EXPERIMENT,
        configure_mlflow,
        create_experiments,
    )
    from src.tracking.reproducibility import log_reproducibility

    configure_mlflow()
    create_experiments()
    mlflow.set_experiment(COMBINED_EXPERIMENT)
    with mlflow.start_run(run_name=f"ct_{args.dataset_version}") as run:
        log_reproducibility(mlflow, dataset_version=args.dataset_version, repo_root=PROJECT_ROOT)
        log_ct_decisions(
            mlflow, args.dataset_version, _load(args.retrain), _load(args.decision),
            args.champion_before, args.candidate_version, args.champion_after,
            args.artifact, args.model_name,
        )
    print(f"Logged CT run {run.info.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
