"""Train the combined ComplaintIQ model (Product + Issue group), log it, optionally register it.

    python -m src.training.train --dataset-version v2

What it does
  1. loads the dataset version and the frozen splits (holdout is never read here).
     v2 (and later) trains the Issue model on the grouped labels; v1 trains it on the raw
     63 Issue categories and sums class probabilities into the same groups at prediction time,
     so every version of the model has the same input/output contract;
  2. fits the Product and Issue-group pipelines with configs/training.yaml;
  3. scores the validation split (primary_score = mean of the two macro-F1 values);
  4. logs params, metrics, Git SHA, dataset version and DVC hashes to MLflow;
  5. logs the combined model and registers it as a new version with alias "candidate".
     It NEVER sets "champion": promotion is a separate, rule-based step.

Smoke test before using DagsHub:  --max-rows 3000 --no-register
Settings come from the environment (MLFLOW_TRACKING_URI / _USERNAME / _PASSWORD) via
src/tracking/mlflow_config.py; nothing secret is read from files or arguments.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.decoding import build_valid_pairs
from src.models.predictor import ComplaintIQPredictor
from src.registry.evaluate import evaluate_with_tables
from src.tracking.mlflow_config import COMBINED_EXPERIMENT
from src.training.data import detect_issue_labels, load_frames, load_group_map

REGISTERED_NAME = "complaintiq-model"


def resolve_config(dataset_version: str, explicit: str = "", root: Path = PROJECT_ROOT) -> Path:
    """--config if given; else configs/training_<version>.yaml when it exists; else configs/training.yaml.

    This lets every dataset version keep its own recorded settings (the v1 baseline and a tuned
    v2 candidate) while the CT workflow just passes the dataset version.
    """
    if explicit:
        return Path(explicit)
    specific = Path(root) / "configs" / f"training_{dataset_version}.yaml"
    return specific if specific.exists() else Path(root) / "configs" / "training.yaml"


def load_training_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_pipeline(cfg: dict, task: str) -> Pipeline:
    t = cfg["tfidf"]
    c = cfg[task]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=t["lowercase"], strip_accents=t["strip_accents"],
            ngram_range=tuple(t["ngram_range"]), min_df=t["min_df"], max_df=t["max_df"],
            max_features=t["max_features"], sublinear_tf=t["sublinear_tf"], dtype=np.float32,
        )),
        ("classifier", LogisticRegression(
            C=c["C"], max_iter=c["max_iter"], solver=c["solver"],
            class_weight=c.get("class_weight"), random_state=cfg["seed"],
        )),
    ])


def fit_predictor(frames: dict, cfg: dict, issue_labels: str = "group", group_map: dict | None = None) -> ComplaintIQPredictor:
    """Fit both pipelines on the training split and build the combined predictor.

    issue_labels="raw" needs the frozen group map: it maps each raw Issue to its group.
    """
    p_train, i_train = frames["product"]["train"], frames["issue"]["train"]
    product = build_pipeline(cfg, "product").fit(p_train["text"], p_train["label"])
    issue = build_pipeline(cfg, "issue").fit(i_train["text"], i_train["label"])

    class_to_group = None
    if issue_labels == "raw":
        if group_map is None:
            raise ValueError("issue_labels='raw' needs the group map.")
        other = group_map["other_label"]
        class_to_group = {c: group_map["mapping"].get(c, other) for c in issue.classes_}
        group_classes = sorted(set(class_to_group.values()))
    else:
        group_classes = list(issue.classes_)
    V = build_valid_pairs(
        i_train["product"], i_train["group"], product.classes_, group_classes,
        cfg["decoding"]["min_pair_count"],
    )
    return ComplaintIQPredictor(product, issue, V, class_to_group)


def flat_params(cfg: dict) -> dict:
    out = {}
    for section, values in cfg.items():
        if isinstance(values, dict):
            out.update({f"{section}.{k}": v for k, v in values.items()})
        else:
            out[section] = values
    return out


def _write_github_output(**values):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in values.items())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-version", required=True, help="label recorded on the run, e.g. v2 (the Git tag dataset-<v>)")
    ap.add_argument("--data", default="", help="default: data/processed/complaints_<dataset-version>.csv")
    ap.add_argument("--issue-labels", choices=["auto", "group", "raw"], default="auto",
                    help="auto: grouped labels when the dataset has Issue_group (v2+), else raw (v1)")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--group-map", default="artifacts/issue_group_map.json")
    ap.add_argument("--config", default="", help="default: configs/training_<dataset-version>.yaml if present, else configs/training.yaml")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--registered-name", default=REGISTERED_NAME)
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0, help="subsample each split (smoke test only)")
    ap.add_argument("--out", default="", help="write {run_id, model_version, metrics} as JSON")
    args = ap.parse_args(argv)

    import mlflow
    import mlflow.pyfunc
    import sklearn
    from mlflow import MlflowClient

    from src.models.pyfunc_model import ComplaintIQModel
    from src.tracking.mlflow_config import configure_mlflow, create_experiments
    from src.tracking.reproducibility import log_reproducibility

    config_path = resolve_config(args.dataset_version)
    if args.config:
        config_path = Path(args.config)
    print(f"Training config: {config_path}")
    cfg = load_training_config(config_path)
    data_path = args.data or f"data/processed/complaints_{args.dataset_version}.csv"
    issue_labels = detect_issue_labels(data_path) if args.issue_labels == "auto" else args.issue_labels
    group_map = load_group_map(args.group_map)
    frames = load_frames(
        data_path, args.splits_dir, splits=("train", "validation"), max_rows=args.max_rows,
        issue_labels=issue_labels, group_map_path=args.group_map,
    )
    print({t: {s: len(f) for s, f in by.items()} for t, by in frames.items()})

    configure_mlflow()
    create_experiments()
    mlflow.set_experiment(COMBINED_EXPERIMENT)

    run_name = args.run_name or f"combined_tfidf_lr_{args.dataset_version}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({
            "task": "combined",
            "model_type": "tfidf_logistic_regression",
            "issue_target": "Issue_group" if issue_labels == "group" else "Issue_raw_mapped_to_groups",
            "evaluation_split": "validation",
            "smoke_test": str(bool(args.max_rows)).lower(),
        })
        mlflow.log_params(flat_params(cfg))
        mlflow.log_params({
            "issue_labels": issue_labels,
            "product_train_rows": len(frames["product"]["train"]),
            "issue_train_rows": len(frames["issue"]["train"]),
        })
        log_reproducibility(mlflow, dataset_version=args.dataset_version, repo_root=PROJECT_ROOT)

        print("Training...")
        predictor = fit_predictor(frames, cfg, issue_labels, group_map)

        print("Scoring validation...")
        metrics, tables = evaluate_with_tables(
            lambda texts: predictor.predict_frame(texts),
            frames["product"]["validation"], frames["issue"]["validation"],
        )
        mlflow.log_metrics({f"validation_{k}": v for k, v in metrics.items()})
        for name, table in tables.items():  # evaluation artifacts: counts and scores, no text
            mlflow.log_text(table.to_csv(index=False), f"evaluation/{name}_validation.csv")
        print(json.dumps(metrics, indent=2))

        mlflow.log_artifact(str(config_path), artifact_path="config")
        if Path(args.group_map).exists():
            mlflow.log_artifact(args.group_map, artifact_path="config")

        with tempfile.TemporaryDirectory() as tmp:
            bundle = predictor.save(Path(tmp) / "bundle")
            info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=ComplaintIQModel(),
                artifacts={"bundle": str(bundle)},
                code_paths=[str(PROJECT_ROOT / "src")],
                pip_requirements=[
                    f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}",
                    "pandas", "joblib",
                ],
            )

        version = None
        if not args.no_register:
            mv = mlflow.register_model(info.model_uri, args.registered_name)
            version = str(mv.version)
            MlflowClient().set_registered_model_alias(args.registered_name, "candidate", version)
            mlflow.set_tag("registry.candidate_version", version)
            print(f"Registered {args.registered_name} version {version} (alias: candidate)")

        result = {"run_id": run.info.run_id, "model_version": version, "metrics": metrics}

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_github_output(run_id=result["run_id"], candidate_version=version or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
