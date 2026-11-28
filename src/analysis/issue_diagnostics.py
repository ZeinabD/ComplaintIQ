"""Inference-only diagnostics for the ComplaintIQ Issue classifier.

Nothing is trained here. It loads already-fitted pipelines, scores the Issue
VALIDATION split only (never the chronological holdout), and writes counts and
metrics (no complaint text) to an output folder.

What it answers, in one pass:
  1. Per-class F1 against class size (are the failures the tiny classes?).
  2. Most-confused label pairs (and whether both labels fall in the same group).
  3. Top-1 / top-3 / top-5 accuracy.
  4. Group-level scores: class probabilities summed within each Issue group.
  5. Product-aware decoding: issue probabilities weighted by the Product model
     (soft), restricted to the predicted product (hard), or to the TRUE product
     (oracle = the ceiling of this idea).

Example:
    python -m src.analysis.issue_diagnostics \
        --data data/processed/complaints_v2.csv \
        --issue-val-ids data/splits/issue_validation_ids.csv \
        --issue-train-ids data/splits/issue_train_ids.csv \
        --group-map artifacts/issue_group_map.json \
        --product-model runs:/f655be19d9fb477083348a062c877cb9/model \
        --issue-model baseline_lr=runs:/026f19a6b0ae4821bf496ee3288b990a/model \
        --issue-model balanced_lr=runs:/8d6a74edbb67432697d41e658c37e23e/model \
        --issue-model linearsvc=runs:/9ef08b51165d481a86808be6b8967a1a/model \
        --out-dir reports/issue_diagnostics

Model specs are MLflow URIs (runs:/..., models:/...) or paths to joblib files.
If your models were logged under a different artifact path than "model", change the URI.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

VARIANTS = ("raw", "soft_product", "hard_product", "oracle_product")


# ----------------------------------------------------------------------------- loading
def find_local_model_dirs(run_id: str, artifacts_dir) -> list:
    """Folders under artifacts_dir whose MLmodel file was logged by this run, newest first.

    Used when MLflow's database points at an old absolute path (for example after the
    project folder was moved) but the model files are still on disk.
    """
    pattern = re.compile(rf"^run_id:\s*{re.escape(run_id)}\s*$", re.MULTILINE)
    root = Path(artifacts_dir)
    hits = []
    if root.is_dir():
        for mlmodel in root.rglob("MLmodel"):
            try:
                if pattern.search(mlmodel.read_text(encoding="utf-8", errors="ignore")):
                    hits.append(mlmodel.parent)
            except OSError:
                continue
    return sorted(hits, key=lambda d: (d / "MLmodel").stat().st_mtime, reverse=True)


def load_model(spec: str, artifacts_dir="mlartifacts"):
    """Load a fitted pipeline from a local MLflow model folder, an MLflow URI, or a joblib file."""
    path = Path(spec)
    if path.is_dir() and (path / "MLmodel").exists():
        import mlflow.sklearn

        return mlflow.sklearn.load_model(str(path))
    if spec.startswith(("runs:/", "models:/", "mlflow-artifacts:/")):
        import mlflow.sklearn  # imported lazily so the script also works without MLflow

        try:
            return mlflow.sklearn.load_model(spec)
        except Exception as exc:  # stale artifact path in the tracking database
            run_id = spec[len("runs:/"):].split("/")[0] if spec.startswith("runs:/") else None
            dirs = find_local_model_dirs(run_id, artifacts_dir) if run_id else []
            if not dirs:
                raise
            print(f"  MLflow could not load {spec} ({type(exc).__name__}); using local folder {dirs[0]}")
            if len(dirs) > 1:
                print(f"  warning: {len(dirs)} model folders match this run, using the newest")
            return mlflow.sklearn.load_model(str(dirs[0]))
    import joblib

    return joblib.load(spec)


def read_ids(path, id_col: str) -> set:
    ids = pd.read_csv(path)
    col = id_col if id_col in ids.columns else ids.columns[0]
    return set(ids[col])


# ----------------------------------------------------------------------------- scoring
def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def class_scores(model, texts):
    """Return (probabilities, kind). LinearSVC has no probabilities, so its decision
    scores are passed through a softmax and flagged as 'softmax_of_scores'."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts), "proba"
    return softmax(model.decision_function(texts)), "softmax_of_scores"


def top_k_accuracy(proba, classes, y_true, k) -> float:
    top = np.argsort(-proba, axis=1)[:, :k]
    hits = (np.asarray(classes)[top] == np.asarray(y_true)[:, None]).any(axis=1)
    return float(hits.mean())


def macro_f1(y_true, y_pred) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def renormalize(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return p / s


# ----------------------------------------------------------------------------- structure
def valid_pair_matrix(train_df, product_col, issue_col, issue_classes, product_classes, min_pair_count):
    """V[i, p] = 1 if issue class i was seen with product p at least min_pair_count times in training."""
    counts = train_df.groupby([issue_col, product_col]).size()
    issue_idx = {c: i for i, c in enumerate(issue_classes)}
    prod_idx = {c: i for i, c in enumerate(product_classes)}
    V = np.zeros((len(issue_classes), len(product_classes)))
    for (issue, product), n in counts.items():
        if n >= min_pair_count and issue in issue_idx and product in prod_idx:
            V[issue_idx[issue], prod_idx[product]] = 1.0
    empty = V.sum(axis=1) == 0  # an issue with no valid product must not be zeroed out
    V[empty, :] = 1.0
    return V, counts.rename("train_count").reset_index()


def group_matrix(issue_classes, group_map):
    groups = group_map["groups"]
    g_idx = {g: i for i, g in enumerate(groups)}
    other = group_map["other_label"]
    G = np.zeros((len(issue_classes), len(groups)))
    for i, c in enumerate(issue_classes):
        G[i, g_idx[group_map["mapping"].get(c, other)]] = 1.0
    return G, groups


def adjust_for_product(variant, proba, V, prod_proba, product_classes, y_product):
    if variant == "raw":
        return proba
    if variant == "soft_product":
        weight = prod_proba @ V.T  # mass of the products where each issue is valid
        return renormalize(proba * weight)
    if variant == "hard_product":
        hat = prod_proba.argmax(axis=1)
        mask = V[:, hat].T
        out = proba * mask
        none = out.sum(axis=1) == 0
        out[none] = proba[none]
        return renormalize(out)
    if variant == "oracle_product":
        idx = {c: i for i, c in enumerate(product_classes)}
        onehot = np.zeros_like(prod_proba)
        for r, p in enumerate(y_product):
            if p in idx:
                onehot[r, idx[p]] = 1.0
            else:
                onehot[r, :] = 1.0
        out = proba * (onehot @ V.T)
        none = out.sum(axis=1) == 0
        out[none] = proba[none]
        return renormalize(out)
    raise ValueError(variant)


# ----------------------------------------------------------------------------- reports
def per_class_table(y_true, y_pred, classes):
    labels = list(classes)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return (
        pd.DataFrame({"issue": labels, "support": s, "precision": p, "recall": r, "f1": f})
        .sort_values("support", ascending=False)
        .reset_index(drop=True)
    )


def confused_pairs(y_true, y_pred, group_map, top=20):
    df = pd.DataFrame({"true": np.asarray(y_true), "pred": np.asarray(y_pred)})
    support = df["true"].value_counts()
    wrong = df[df["true"] != df["pred"]]
    pairs = wrong.groupby(["true", "pred"]).size().rename("count").reset_index()
    pairs["share_of_true_class"] = pairs.apply(lambda r: r["count"] / support[r["true"]], axis=1)
    other = group_map["other_label"]
    gm = group_map["mapping"]
    pairs["same_group"] = pairs.apply(
        lambda r: gm.get(r["true"], other) == gm.get(r["pred"], other), axis=1
    )
    return pairs.sort_values("count", ascending=False).head(top).reset_index(drop=True)


def summarize(model_name, variant, level, y_true, proba, classes, score_kind, other_label=None):
    classes = np.asarray(classes)
    y_pred = classes[proba.argmax(axis=1)]
    row = {
        "model": model_name,
        "variant": variant,
        "level": level,
        "score_kind": score_kind,
        "n": len(y_true),
        "accuracy": float((np.asarray(y_true) == y_pred).mean()),
        "macro_f1": macro_f1(list(y_true), list(y_pred)),
        "top3": top_k_accuracy(proba, classes, y_true, 3),
        "top5": top_k_accuracy(proba, classes, y_true, 5),
    }
    if other_label is not None:
        keep = np.asarray(y_true) != other_label
        row["macro_f1_excl_other"] = (
            macro_f1(list(np.asarray(y_true)[keep]), [p for p in y_pred[keep]]) if keep.any() else np.nan
        )
    return row, y_pred


# ----------------------------------------------------------------------------- main
def run(args) -> pd.DataFrame:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    group_map = json.loads(Path(args.group_map).read_text(encoding="utf-8"))

    cols = [args.id_col, args.text_col, args.product_col, args.issue_col]
    df = pd.read_csv(args.data, usecols=cols)
    train = df[df[args.id_col].isin(read_ids(args.issue_train_ids, args.id_col))]
    val = df[df[args.id_col].isin(read_ids(args.issue_val_ids, args.id_col))]
    if args.max_rows:
        val = val.sample(n=min(args.max_rows, len(val)), random_state=0)
    texts = val[args.text_col].astype(str).tolist()
    y_issue = val[args.issue_col].to_numpy()
    y_product = val[args.product_col].to_numpy()
    y_group = pd.Series(y_issue).map(group_map["mapping"]).fillna(group_map["other_label"]).to_numpy()
    print(f"Validation rows scored: {len(val):,} (holdout is never read)")

    prod_model = load_model(args.product_model, args.artifacts_dir)
    prod_proba, _ = class_scores(prod_model, texts)
    product_classes = list(prod_model.classes_)
    prod_pred = np.asarray(product_classes)[prod_proba.argmax(axis=1)]
    prod_acc = float((prod_pred == y_product).mean())
    prod_f1 = macro_f1(list(y_product), list(prod_pred))
    print(f"Product model on these rows: accuracy {prod_acc:.4f}, macro-F1 {prod_f1:.4f}")

    rows = []
    for spec in args.issue_model:
        name, _, uri = spec.partition("=")
        if not uri:
            name, uri = Path(spec).stem, spec
        model = load_model(uri, args.artifacts_dir)
        classes = list(model.classes_)
        proba, kind = class_scores(model, texts)

        V, pair_counts = valid_pair_matrix(
            train, args.product_col, args.issue_col, classes, product_classes, args.min_pair_count
        )
        G, groups = group_matrix(classes, group_map)

        for variant in VARIANTS:
            adj = adjust_for_product(variant, proba, V, prod_proba, product_classes, y_product)
            row, y_pred = summarize(name, variant, "issue", y_issue, adj, classes, kind)
            rows.append(row)
            grouped = adj @ G
            grow, _ = summarize(
                name, variant, "group", y_group, grouped, groups, kind, group_map["other_label"]
            )
            rows.append(grow)
            if variant == "raw":
                per_class_table(y_issue, y_pred, classes).to_csv(out / f"per_class_{name}.csv", index=False)
                confused_pairs(y_issue, y_pred, group_map).to_csv(
                    out / f"confused_pairs_{name}.csv", index=False
                )
        pair_counts.sort_values("train_count", ascending=False).to_csv(
            out / "issue_product_pairs.csv", index=False
        )
        print(f"  scored {name} ({kind})")

    summary = pd.DataFrame(rows)
    summary.insert(0, "product_accuracy", prod_acc)
    summary.insert(1, "product_macro_f1", prod_f1)
    summary.to_csv(out / "summary.csv", index=False)

    if args.log_mlflow:
        import mlflow

        mlflow.set_experiment("ComplaintIQ - Issue diagnostics")
        with mlflow.start_run(run_name="issue-diagnostics"):
            mlflow.log_param("split", "issue_validation")
            mlflow.log_param("n_rows", len(val))
            for r in rows:
                key = f"{r['model']}.{r['variant']}.{r['level']}"
                mlflow.log_metric(f"{key}.macro_f1", r["macro_f1"])
                mlflow.log_metric(f"{key}.top3", r["top3"])
            mlflow.log_artifacts(str(out), artifact_path="issue_diagnostics")
    return summary


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--issue-val-ids", required=True)
    ap.add_argument("--issue-train-ids", required=True)
    ap.add_argument("--group-map", required=True, help="JSON written by src.data.issue_groups")
    ap.add_argument("--product-model", required=True)
    ap.add_argument("--issue-model", action="append", required=True, help="NAME=URI-or-path; repeatable")
    ap.add_argument("--out-dir", default="reports/issue_diagnostics")
    ap.add_argument("--artifacts-dir", default="mlartifacts",
                    help="local MLflow artifact folder, searched if a runs:/ URI cannot be loaded")
    ap.add_argument("--id-col", default="Complaint ID")
    ap.add_argument("--text-col", default="Consumer complaint narrative")
    ap.add_argument("--product-col", default="Product")
    ap.add_argument("--issue-col", default="Issue")
    ap.add_argument("--min-pair-count", type=int, default=5,
                    help="a (product, issue) pair is 'valid' if seen this often in training")
    ap.add_argument("--max-rows", type=int, default=0, help="score a random subset (quick check)")
    ap.add_argument("--log-mlflow", action="store_true")
    return ap


def main(argv=None) -> int:
    summary = run(build_parser().parse_args(argv))
    show = ["model", "variant", "level", "accuracy", "macro_f1", "top3"]
    print(summary[show].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
