
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "complaints_v1.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"

CUTOFF_DATE = pd.Timestamp("2020-11-17")
MIN_ISSUE_SAMPLES = 100

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def check_no_overlap(partitions, task_name):
    """Ensure that no complaint ID appears in multiple partitions."""

    names = list(partitions.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(partitions[names[i]]) & set(partitions[names[j]])

            if overlap:
                raise ValueError(
                    f"{task_name}: overlap between "
                    f"{names[i]} and {names[j]}: {len(overlap)} IDs"
                )


def save_ids(ids, filename):
    """Save complaint IDs for one partition."""

    output_file = OUTPUT_DIR / filename

    pd.DataFrame({"Complaint ID": ids}).to_csv(
        output_file,
        index=False
    )

    print(f"Saved: {output_file.name} ({len(ids):,} IDs)")


def get_class_counts(df, target):
    """Return category counts as a JSON-compatible dictionary."""

    return {
        str(label): int(count)
        for label, count in df[target].value_counts().items()
    }


# --------------------------------------------------
# Load and validate data
# --------------------------------------------------

def main():

    print("========== DATASET SPLITTING ==========")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    df["Date received"] = pd.to_datetime(
        df["Date received"],
        errors="coerce"
    )

    if df["Date received"].isna().any():
        raise ValueError("Invalid dates found in the dataset.")

    if df["Complaint ID"].duplicated().any():
        raise ValueError("Duplicate Complaint IDs found.")

    print(f"Total rows: {len(df):,}")

    # --------------------------------------------------
    # 1. Common chronological development / holdout split
    # --------------------------------------------------

    development = df[df["Date received"] < CUTOFF_DATE].copy()
    holdout = df[df["Date received"] >= CUTOFF_DATE].copy()

    if len(development) + len(holdout) != len(df):
        raise ValueError("Chronological split lost rows.")

    print("\n========== CHRONOLOGICAL PARTITIONS ==========")
    print(f"Cutoff: {CUTOFF_DATE.date()}")
    print(f"Development: {len(development):,}")
    print(f"Holdout: {len(holdout):,}")

    # --------------------------------------------------
    # 2. Product classification
    # --------------------------------------------------

    product_train, product_val = train_test_split(
        development,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=development["Product"]
    )

    product_partitions = {
        "train": product_train["Complaint ID"].tolist(),
        "validation": product_val["Complaint ID"].tolist(),
        "holdout": holdout["Complaint ID"].tolist()
    }

    check_no_overlap(product_partitions, "Product")

    product_all_ids = set().union(
        *(set(ids) for ids in product_partitions.values())
    )

    if product_all_ids != set(df["Complaint ID"]):
        raise ValueError("Product partitions do not cover the full dataset.")

    # --------------------------------------------------
    # 3. Issue classification
    # --------------------------------------------------

    # Determine eligible Issue categories using development data only.
    issue_counts = development["Issue"].value_counts()

    eligible_issues = issue_counts[
        issue_counts >= MIN_ISSUE_SAMPLES
    ].index

    issue_development = development[
        development["Issue"].isin(eligible_issues)
    ].copy()

    issue_holdout = holdout[
        holdout["Issue"].isin(eligible_issues)
    ].copy()

    issue_train, issue_val = train_test_split(
        issue_development,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=issue_development["Issue"]
    )

    issue_partitions = {
        "train": issue_train["Complaint ID"].tolist(),
        "validation": issue_val["Complaint ID"].tolist(),
        "holdout": issue_holdout["Complaint ID"].tolist()
    }

    check_no_overlap(issue_partitions, "Issue")

    issue_all_ids = set().union(
        *(set(ids) for ids in issue_partitions.values())
    )

    expected_issue_ids = set(
        df.loc[df["Issue"].isin(eligible_issues), "Complaint ID"]
    )

    if issue_all_ids != expected_issue_ids:
        raise ValueError("Issue partitions do not cover eligible complaints.")

    # --------------------------------------------------
    # 4. Save ID files
    # --------------------------------------------------

    print("\n========== SAVING PARTITIONS ==========")

    for name, ids in product_partitions.items():
        save_ids(ids, f"product_{name}_ids.csv")

    for name, ids in issue_partitions.items():
        save_ids(ids, f"issue_{name}_ids.csv")

    # --------------------------------------------------
    # 5. Save split metadata
    # --------------------------------------------------

    summary = {
        "source": "complaints_v1.csv",
        "cutoff_date": str(CUTOFF_DATE.date()),
        "development_rows": int(len(development)),
        "holdout_rows": int(len(holdout)),
        "validation_size": VALIDATION_SIZE,
        "random_state": RANDOM_STATE,
        "issue_minimum_development_samples": MIN_ISSUE_SAMPLES,
        "eligible_issue_categories": sorted(
            str(issue) for issue in eligible_issues
        ),
        "eligible_issue_count": int(len(eligible_issues)),
        "product": {
            name: {
                "rows": len(partitions[name]),
                "class_counts": get_class_counts(
                    {
                        "train": product_train,
                        "validation": product_val,
                        "holdout": holdout
                    }[name],
                    "Product"
                )
            }
            for name in product_partitions
            for partitions in [product_partitions]
        },
        "issue": {
            name: {
                "rows": len(partitions[name]),
                "class_counts": get_class_counts(
                    {
                        "train": issue_train,
                        "validation": issue_val,
                        "holdout": issue_holdout
                    }[name],
                    "Issue"
                )
            }
            for name in issue_partitions
            for partitions in [issue_partitions]
        }
    }

    with open(OUTPUT_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # --------------------------------------------------
    # 6. Final report
    # --------------------------------------------------

    print("\n========== FINAL SPLIT SUMMARY ==========")

    print("\nProduct:")
    for name, ids in product_partitions.items():
        print(f"{name.capitalize():12}: {len(ids):,}")

    print(f"Product categories: {development['Product'].nunique()}")

    print("\nIssue:")
    for name, ids in issue_partitions.items():
        print(f"{name.capitalize():12}: {len(ids):,}")

    print(f"Issue categories: {len(eligible_issues)}")
    print(f"Excluded Issue categories: {80 - len(eligible_issues)}")

    print("\nAll overlap and coverage checks passed.")
    print("========== SPLITTING COMPLETED ==========")


if __name__ == "__main__":
    main()
