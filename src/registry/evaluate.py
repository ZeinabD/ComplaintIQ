"""Evaluate a model (champion or candidate) on a split and write metrics JSON.

The same function scores both models on the SAME rows, so the promotion rule compares
like with like. The metric names match configs/promotion_rule.yaml.

    python -m src.registry.evaluate \
        --model-uri "models:/complaintiq-model@champion" \
        --data data/processed/complaints_v2.csv --splits-dir data/splits \
        --split validation --out reports/champion_metrics.json

Truth labels are always the Issue GROUPS (common taxonomy), so a model trained on v1 labels
and one trained on v2 labels are scored on the same observations and the same classes.

The chronological holdout is the held-out set for the promotion gates (champion and candidate
are both scored on it), so it is refused unless --allow-holdout is passed. Never use it to tune.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.registry.promotion import compute_primary_score


def _macro_f1(y_true, y_pred) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def _per_class(y_true, y_pred) -> pd.DataFrame:
    labels = sorted(set(y_true) | set(y_pred))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return (
        pd.DataFrame({"class": labels, "support": support, "precision": p, "recall": r, "f1": f})
        .sort_values("support", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_with_tables(predict_fn, product_frame: pd.DataFrame, issue_frame: pd.DataFrame):
    """predict_fn(list[str]) -> DataFrame with product, issue_group, issue_top3 columns.

    Returns (metrics, tables): tables has per-class precision/recall/F1 for Product and
    Issue group (counts and scores only, never complaint text).
    """
    p_out = predict_fn(product_frame["text"].tolist())
    i_out = predict_fn(issue_frame["text"].tolist())

    truth_col = "group" if "group" in issue_frame.columns else "label"
    y_p, hat_p = product_frame["label"].to_numpy(), p_out["product"].to_numpy()
    y_i, hat_i = issue_frame[truth_col].to_numpy(), i_out["issue_group"].to_numpy()
    top3 = [y in set(row) for y, row in zip(y_i, i_out["issue_top3"])]

    metrics = {
        "product_accuracy": float((y_p == hat_p).mean()),
        "product_macro_f1": _macro_f1(list(y_p), list(hat_p)),
        "issue_group_accuracy": float((y_i == hat_i).mean()),
        "issue_group_macro_f1": _macro_f1(list(y_i), list(hat_i)),
        "issue_group_top3_accuracy": float(np.mean(top3)),
        "n_product_rows": int(len(y_p)),
        "n_issue_rows": int(len(y_i)),
    }
    metrics["primary_score"] = compute_primary_score(metrics)
    tables = {"per_class_product": _per_class(y_p, hat_p), "per_class_issue_group": _per_class(y_i, hat_i)}
    return metrics, tables


def compute_metrics(predict_fn, product_frame: pd.DataFrame, issue_frame: pd.DataFrame) -> dict:
    return evaluate_with_tables(predict_fn, product_frame, issue_frame)[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--data", default="data/processed/complaints_v2.csv")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--group-map", default="artifacts/issue_group_map.json",
                    help="frozen map used to put every dataset version's Issue labels in the common groups")
    ap.add_argument("--tables-dir", default="", help="also write per-class report CSVs here")
    ap.add_argument("--split", choices=["validation", "holdout"], default="validation")
    ap.add_argument("--allow-holdout", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0, help="score a random subset (smoke test)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    if args.split == "holdout" and not args.allow_holdout:
        raise SystemExit("Refusing to read the holdout without --allow-holdout (final evaluation only).")

    import mlflow.pyfunc

    from src.tracking.mlflow_config import configure_mlflow
    from src.training.data import load_frames

    configure_mlflow()
    frames = load_frames(
        args.data, args.splits_dir, splits=(args.split,), max_rows=args.max_rows,
        issue_labels="auto", group_map_path=args.group_map,
    )
    model = mlflow.pyfunc.load_model(args.model_uri)

    def predict(texts):
        return model.predict(pd.DataFrame({"text": texts}))

    metrics, tables = evaluate_with_tables(predict, frames["product"][args.split], frames["issue"][args.split])
    if args.tables_dir:
        Path(args.tables_dir).mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(Path(args.tables_dir) / f"{name}.csv", index=False)
    metrics.update({"split": args.split, "model_uri": args.model_uri})
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
