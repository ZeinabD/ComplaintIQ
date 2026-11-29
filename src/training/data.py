"""Load the task frames (Product and Issue) from a dataset version and the frozen splits.

Two kinds of Issue labels are involved:
  * ``group``  the label space the app reports (32 Issue groups, dataset v2);
  * ``raw``    the original 63 Issue categories (dataset v1).
Every Issue frame carries BOTH: ``label`` is what a model is trained on, ``group`` is the
common taxonomy used to score every model, so a model trained on v1 labels and one trained
on v2 labels are compared on the same observations and the same classes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ID_COL = "Complaint ID"
TEXT_COL = "Consumer complaint narrative"
PRODUCT_COL = "Product"
ISSUE_COL = "Issue"
GROUP_COL = "Issue_group"
ELIGIBLE_COL = "Issue_eligible"
REQUIRED = [ID_COL, TEXT_COL, PRODUCT_COL, ISSUE_COL]


def read_ids(path) -> set:
    ids = pd.read_csv(path)
    col = ID_COL if ID_COL in ids.columns else ids.columns[0]
    return set(ids[col].dropna().astype(str))


def load_group_map(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def detect_issue_labels(data_path) -> str:
    """'group' when the dataset has grouped labels (v2+), otherwise 'raw' (v1)."""
    header = pd.read_csv(data_path, nrows=0).columns
    return "group" if GROUP_COL in header else "raw"


def load_frames(
    data_path,
    splits_dir,
    splits=("train", "validation"),
    max_rows: int = 0,
    seed: int = 0,
    issue_labels: str = "auto",
    group_map_path=None,
) -> dict:
    """Return {"product": {split: DataFrame[text, label]},
                "issue":   {split: DataFrame[text, product, label, group]}}.

    ``issue_labels``: "group" trains on Issue_group, "raw" on the original Issue, "auto"
    picks "group" when the dataset has that column. The ``group`` column is always filled:
    from Issue_group when present, otherwise by applying the frozen group map to the raw
    Issue (needs ``group_map_path``). The holdout is only loaded when asked for.
    """
    data_path, splits_dir = Path(data_path), Path(splits_dir)
    header = list(pd.read_csv(data_path, nrows=0).columns)
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise ValueError(f"{data_path} is missing columns {missing}.")
    has_group = GROUP_COL in header
    if issue_labels == "auto":
        issue_labels = "group" if has_group else "raw"
    if issue_labels not in ("group", "raw"):
        raise ValueError("issue_labels must be 'auto', 'group' or 'raw'.")
    if issue_labels == "group" and not has_group:
        raise ValueError(
            f"{data_path} has no {GROUP_COL} column. Train on grouped labels with dataset v2 or "
            "later, or pass issue_labels='raw' for dataset v1."
        )
    if not has_group and group_map_path is None:
        raise ValueError("Dataset has no Issue_group column: pass the frozen group map (artifacts/issue_group_map.json).")

    cols = REQUIRED + ([GROUP_COL] if has_group else []) + ([ELIGIBLE_COL] if ELIGIBLE_COL in header else [])
    df = pd.read_csv(data_path, usecols=cols, low_memory=False)
    df["_id"] = df[ID_COL].astype(str)
    if has_group:
        df["_group"] = df[GROUP_COL]
    else:
        gm = load_group_map(group_map_path)
        df["_group"] = df[ISSUE_COL].map(gm["mapping"]).fillna(gm["other_label"])
    # Issue split files only list eligible rows; the flag (v2) is an extra safety filter.
    if ELIGIBLE_COL in df.columns:
        eligible = df[ELIGIBLE_COL].astype(str).str.lower().isin(["true", "1"])
    else:
        eligible = pd.Series(True, index=df.index)

    frames = {"product": {}, "issue": {}}
    for task in ("product", "issue"):
        base = df if task == "product" else df[eligible]
        for split in splits:
            ids = read_ids(splits_dir / f"{task}_{split}_ids.csv")
            part = base[base["_id"].isin(ids)]
            if max_rows and len(part) > max_rows:
                part = part.sample(n=max_rows, random_state=seed)
            if part.empty:
                raise ValueError(f"{task} {split}: no rows matched the split file.")
            label_col = PRODUCT_COL if task == "product" else (ISSUE_COL if issue_labels == "raw" else "_group")
            if part[label_col].isna().any() or part[TEXT_COL].isna().any():
                raise ValueError(f"{task} {split}: missing labels or narratives.")
            out = pd.DataFrame(
                {"text": part[TEXT_COL].astype(str).to_numpy(), "label": part[label_col].astype(str).to_numpy()}
            )
            if task == "issue":
                out["product"] = part[PRODUCT_COL].astype(str).to_numpy()
                out["group"] = part["_group"].astype(str).to_numpy()
            frames[task][split] = out.reset_index(drop=True)

    if not max_rows and "train" in splits:  # a subsample can legitimately miss rare classes
        for task, by_split in frames.items():
            seen = set(by_split["train"]["label"])
            for split, frame in by_split.items():
                unseen = set(frame["label"]) - seen
                if split != "train" and unseen:
                    raise ValueError(f"{task} {split}: labels absent from training: {sorted(unseen)}")
    return frames
