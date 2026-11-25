
import json
from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

V1_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_v1.csv"
SUMMARY_PATH = PROJECT_ROOT / "data" / "splits" / "split_summary.json"
V2_PATH = PROJECT_ROOT / "data" / "processed" / "complaints_v2.csv"


def main():
    print("========== PREPARING DATASET V2 ==========")

    # Load dataset v1
    df = pd.read_csv(V1_PATH)
    print(f"Dataset v1 rows: {len(df):,}")

    # Load the existing split summary
    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file)

    eligible_issues = set(summary["eligible_issue_categories"])

    # Validate the eligibility definition
    if len(eligible_issues) != summary["eligible_issue_count"]:
        raise ValueError("Eligible Issue category count does not match summary.")

    missing_categories = eligible_issues - set(df["Issue"].unique())

    if missing_categories:
        raise ValueError(
            f"Eligible categories missing from v1: {missing_categories}"
        )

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
            f"Expected {expected_eligible:,} eligible records, "
            f"but found {actual_eligible:,}."
        )

    if len(df) != 439860:
        raise ValueError("Unexpected number of records in dataset v2.")

    # Save dataset v2
    V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(V2_PATH, index=False)

    print("\n========== DATASET V2 SUMMARY ==========")
    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Product categories: {df['Product'].nunique()}")
    print(f"Issue categories: {df['Issue'].nunique()}")
    print(f"Eligible Issue categories: {len(eligible_issues)}")
    print(f"Issue-eligible records: {actual_eligible:,}")
    print(f"Issue-ineligible records: {len(df) - actual_eligible:,}")

    print("\nEligibility distribution:")
    print(df["Issue_eligible"].value_counts())

    print(f"\nDataset v2 saved to: {V2_PATH}")


if __name__ == "__main__":
    main()
