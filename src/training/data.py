"""Load the task frames (Product and Issue-group) from a dataset version and the frozen splits."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ID_COL = "Complaint ID"
TEXT_COL = "Consumer complaint narrative"
PRODUCT_COL = "Product"
GROUP_COL = "Issue_group"
ELIGIBLE_COL = "Issue_eligible"
REQUIRED = [ID_COL, TEXT_COL, PRODUCT_COL, GROUP_COL, ELIGIBLE_COL]


def read_ids(path) -> set:
    ids = pd.read_csv(path)
    col = ID_COL if ID_COL in ids.columns else ids.columns[0]
    return set(ids[col].dropna().astype(str))


def load_frames(data_path, splits_dir, splits=("train", "validation"), max_rows: int = 0, seed: int = 0) -> dict:
    """Return {"product": {split: DataFrame[text, label]}, "issue": {split: DataFrame[text, product, label]}}.

    The Issue target is the grouped label (Issue_group). Datasets without it (dataset v1)
    are rejected with a clear message. The holdout is only loaded when asked for.
    """
    data_path, splits_dir = Path(data_path), Path(splits_dir)
    header = pd.read_csv(data_path, nrows=0).columns
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise ValueError(
            f"{data_path} is missing columns {missing}. Training needs dataset v2 or later "
            f"(grouped Issue labels); run `dvc repro` / `dvc pull` for that dataset version."
        )
    df = pd.read_csv(data_path, usecols=REQUIRED, low_memory=False)
    df["_id"] = df[ID_COL].astype(str)
    eligible = df[ELIGIBLE_COL].astype(str).str.lower().isin(["true", "1"])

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
            label = PRODUCT_COL if task == "product" else GROUP_COL
            if part[label].isna().any() or part[TEXT_COL].isna().any():
                raise ValueError(f"{task} {split}: missing labels or narratives.")
            out = pd.DataFrame(
                {"text": part[TEXT_COL].astype(str).to_numpy(), "label": part[label].astype(str).to_numpy()}
            )
            if task == "issue":
                out["product"] = part[PRODUCT_COL].astype(str).to_numpy()
            frames[task][split] = out.reset_index(drop=True)

    if not max_rows:  # a subsample can legitimately miss rare classes
        for task, by_split in frames.items():
            seen = set(by_split["train"]["label"])
            for split, frame in by_split.items():
                unseen = set(frame["label"]) - seen
                if split != "train" and unseen:
                    raise ValueError(f"{task} {split}: labels absent from training: {sorted(unseen)}")
    return frames
