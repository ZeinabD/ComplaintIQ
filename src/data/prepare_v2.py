"""Prepare dataset v2 = dataset v1 + Issue eligibility flag + grouped Issue labels.

v2 is a documented label correction: near-duplicate Issue wordings are merged and rare
Issues become "Other" (rules in configs/issue_groups.yaml). The group map is derived from
the Issue TRAINING split only, so nothing from validation or the holdout influences it.
No rows are removed.

Run from the repo root:   python -m src.data.prepare_v2
"""
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # also works as `python src/data/prepare_v2.py`
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.issue_groups import apply_group_map, build_group_map, load_config  # noqa: E402

EXPECTED_ROWS = 439860
ID_COL = "Complaint ID"


def _read_ids(path: Path) -> set:
    ids = pd.read_csv(path)
    col = ID_COL if ID_COL in ids.columns else ids.columns[0]
    return set(ids[col])


def main(root=PROJECT_ROOT, expected_rows=EXPECTED_ROWS):
    root = Path(root)
    v1_path = root / "data" / "processed" / "complaints_v1.csv"
    v2_path = root / "data" / "processed" / "complaints_v2.csv"
    splits_dir = root / "data" / "splits"
    summary_path = splits_dir / "split_summary.json"
    config_path = root / "configs" / "issue_groups.yaml"
    map_path = root / "artifacts" / "issue_group_map.json"

    print("========== PREPARING DATASET V2 ==========")

    # Load dataset v1
    df = pd.read_csv(v1_path)
    print(f"Dataset v1 rows: {len(df):,}")

    # Load the existing split summary
    with open(summary_path, "r", encoding="utf-8") as file:
        summary = json.load(file)

    eligible_issues = set(summary["eligible_issue_categories"])

    # Validate the eligibility definition
    if len(eligible_issues) != summary["eligible_issue_count"]:
        raise ValueError("Eligible Issue category count does not match summary.")

    missing_categories = eligible_issues - set(df["Issue"].unique())
    if missing_categories:
        raise ValueError(f"Eligible categories missing from v1: {missing_categories}")

    # Add eligibility indicator without removing any records
    df["Issue_eligible"] = df["Issue"].isin(eligible_issues)

    # Validate expected record counts
    expected_eligible = (
        summary["issue"]["train"]["rows"]
        + summary["issue"]["validation"]["rows"]
        + summary["issue"]["holdout"]["rows"]
    )
    actual_eligible = int(df["Issue_eligible"].sum())
    if actual_eligible != expected_eligible:
        raise ValueError(
            f"Expected {expected_eligible:,} eligible records, but found {actual_eligible:,}."
        )
    if len(df) != expected_rows:
        raise ValueError("Unexpected number of records in dataset v2.")

    # ---- Grouped Issue labels (derived from the Issue TRAIN split only)
    cfg = load_config(config_path)
    split_ids = {s: _read_ids(splits_dir / f"issue_{s}_ids.csv") for s in ("train", "validation", "holdout")}
    train_mask = df[ID_COL].isin(split_ids["train"])
    if not train_mask.any():
        raise ValueError("No training rows matched issue_train_ids.csv.")

    group_map = build_group_map(df.loc[train_mask, "Issue"], cfg)
    df["Issue_group"] = apply_group_map(df["Issue"], group_map)
    if df["Issue_group"].isna().any():
        raise ValueError("Issue_group contains missing values.")

    train_groups = set(df.loc[train_mask, "Issue_group"])
    for split in ("validation", "holdout"):
        unseen = set(df.loc[df[ID_COL].isin(split_ids[split]), "Issue_group"]) - train_groups
        if unseen:
            raise ValueError(f"{split}: Issue groups absent from training: {sorted(unseen)}")

    # Save dataset v2 and the frozen group map
    v2_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(v2_path, index=False)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    with open(map_path, "w", encoding="utf-8") as file:
        json.dump(group_map, file, indent=2, sort_keys=True, ensure_ascii=False)

    other = group_map["other_label"]
    other_share = group_map["train_group_counts"][other] / int(train_mask.sum())

    print("\n========== DATASET V2 SUMMARY ==========")
    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Product categories: {df['Product'].nunique()}")
    print(f"Issue categories (raw): {df['Issue'].nunique()}")
    print(f"Eligible Issue categories: {len(eligible_issues)}")
    print(f"Issue groups (incl. {other!r}): {len(group_map['groups'])}")
    print(f"{other!r} share of Issue training rows: {other_share:.2%}")
    print(f"Issue-eligible records: {actual_eligible:,}")
    print(f"Issue-ineligible records: {len(df) - actual_eligible:,}")
    print(f"\nDataset v2 saved to: {v2_path}")
    print(f"Issue group map saved to: {map_path}")


if __name__ == "__main__":
    main()
