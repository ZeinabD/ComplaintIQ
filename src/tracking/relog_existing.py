"""Copy existing LOCAL MLflow runs to the shared (DagsHub) server without retraining.

Your four baseline models were trained before the shared server existed. This script reads
each run from the local SQLite store, loads its saved model from `mlartifacts/`, and logs a
new run on the shared server with the same params, metrics and model, plus the
reproducibility metadata the course asks for. Re-running it skips runs already copied.

    # destination = MLFLOW_TRACKING_URI / _USERNAME / _PASSWORD in the environment
    python -m src.tracking.relog_existing --dataset-version v1 --dataset-ref dataset-v1

Dataset: these models were trained on the labels as they were BEFORE grouping, i.e.
dataset v1. `--dataset-ref` is the Git tag whose dvc.lock gives the DVC hashes and commit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_RUNS = {
    "product_baseline_lr": "f655be19d9fb477083348a062c877cb9",
    "issue_baseline_lr": "026f19a6b0ae4821bf496ee3288b990a",
    "issue_balanced_lr": "8d6a74edbb67432697d41e658c37e23e",
    "issue_linearsvc": "9ef08b51165d481a86808be6b8967a1a",
}


def run_with_tag(mlflow, experiment_name: str, source_run_id: str):
    """The already-copied run on the destination server, or None."""
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return None
    found = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.relogged_from_run_id = '{source_run_id}'",
        output_format="list",
    )
    return found[0] if found else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-uri", default=None, help="default: sqlite:///mlflow.db in the project root")
    ap.add_argument("--artifacts-dir", default="mlartifacts")
    ap.add_argument("--dataset-version", default="v1")
    ap.add_argument("--dataset-ref", default="dataset-v1", help="Git tag of the dataset version")
    ap.add_argument("--run", action="append", default=[], help="NAME=RUN_ID (repeatable); default: the four baselines")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    from src.analysis.issue_diagnostics import find_local_model_dirs
    from src.tracking.mlflow_config import (
        LOCAL_TRACKING_URI,
        configure_mlflow,
        is_remote,
    )
    from src.tracking.reproducibility import git_sha_at_ref, read_dvc_hashes_at_ref

    runs = dict(r.split("=", 1) for r in args.run) if args.run else DEFAULT_RUNS
    source = MlflowClient(tracking_uri=args.source_uri or LOCAL_TRACKING_URI)
    dest_uri = configure_mlflow()
    if not is_remote(dest_uri):
        raise SystemExit("MLFLOW_TRACKING_URI must point at the shared server; it is not set (or is local).")

    sha = git_sha_at_ref(args.dataset_ref, PROJECT_ROOT) or "unknown"
    hashes = {p: h for p, h in read_dvc_hashes_at_ref(args.dataset_ref, PROJECT_ROOT).items() if p.startswith("data/")}
    print(f"Destination: {dest_uri}\nDataset {args.dataset_version} = {args.dataset_ref} ({sha[:8]}), {len(hashes)} DVC hashes")

    for name, run_id in runs.items():
        old = source.get_run(run_id)
        exp_name = source.get_experiment(old.info.experiment_id).name
        if run_with_tag(mlflow, exp_name, run_id) is not None:
            print(f"- {name}: already copied, skipping")
            continue
        dirs = find_local_model_dirs(run_id, args.artifacts_dir)
        if not dirs:
            print(f"- {name}: no saved model for run {run_id} under {args.artifacts_dir}/, skipping")
            continue
        if args.dry_run:
            print(f"- {name}: would copy run {run_id} ({exp_name}) with model {dirs[0]}")
            continue

        model = mlflow.sklearn.load_model(str(dirs[0]))
        mlflow.set_experiment(exp_name)
        with mlflow.start_run(run_name=old.data.tags.get("mlflow.runName", name)) as new:
            for key, value in old.data.params.items():
                mlflow.log_param(key, str(value)[:500])
            for key, value in old.data.metrics.items():
                mlflow.log_metric(key, value)
            carried = {k: v for k, v in old.data.tags.items() if not k.startswith("mlflow.")}
            mlflow.set_tags(carried)
            mlflow.set_tags({
                "relogged_from_run_id": run_id,
                "relogged_without_retraining": "true",
                "dataset_version": args.dataset_version,   # replaces the old notebook tag
                "legacy_dataset_version_tag": carried.get("dataset_version", ""),
                "git_commit_of_dataset": sha,
                "label_space": "raw_labels_before_grouping",
            })
            mlflow.log_param("dataset_version", args.dataset_version)
            mlflow.log_param("git_commit", sha)
            for path, md5 in sorted(hashes.items()):
                mlflow.log_param(f"dvc_hash.{path}", md5)
            mlflow.sklearn.log_model(model, artifact_path="model")
        print(f"- {name}: copied {run_id} -> {new.info.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
