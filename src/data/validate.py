from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaints_v1.csv"
)

df = pd.read_csv(DATA_PATH, low_memory=False)

narrative_col = "Consumer complaint narrative"

print("========== DATASET VALIDATION ==========")

# Basic information
print(f"\nTotal rows: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Duplicate complaint IDs
print("\nDuplicate complaint IDs:")
print(df["Complaint ID"].duplicated().sum())

# Empty narratives
empty_narratives = (
    df[narrative_col]
    .fillna("")
    .str.strip()
    .eq("")
)

print(f"\nEmpty narratives: {empty_narratives.sum()}")

# Unique target labels
print(f"\nUnique products: {df['Product'].nunique()}")
print(f"Unique issues: {df['Issue'].nunique()}")

# Narrative length
word_counts = df[narrative_col].str.split().str.len()

print("\nNarrative word count:")
print(word_counts.describe())

# Most frequent products
print("\nTop 10 products:")
print(df["Product"].value_counts().head(10))

# Most frequent issues
print("\nTop 10 issues:")
print(df["Issue"].value_counts().head(10))


# Additional quality investigation

print("\n========== CLASS IMBALANCE ==========")

issue_counts = df["Issue"].value_counts()

print("\nIssues with fewer than 100 examples:")
print((issue_counts < 100).sum())

print("\nIssues with fewer than 500 examples:")
print((issue_counts < 500).sum())

print("\nFive least frequent issues:")
print(issue_counts.tail(5))

# Investigate very short narratives
short_narratives = word_counts <= 5

print("\n========== SHORT NARRATIVES ==========")

print(
    f"Narratives with 5 words or fewer: "
    f"{short_narratives.sum():,}"
)

print(
    f"Percentage: "
    f"{short_narratives.mean() * 100:.2f}%"
)

print("\nExamples of shortest narratives:")
print(
    df.loc[short_narratives, [
        "Product",
        "Issue",
        narrative_col
    ]].head(5).to_string(index=False)
)

print("\n========== RARE ISSUE IMPACT ==========")

total_rows = len(df)

for threshold in [20, 50, 100, 500]:
    rare_issues = issue_counts[issue_counts < threshold]
    affected_rows = rare_issues.sum()

    print(f"\nMinimum threshold: {threshold}")
    print(f"Issue classes affected: {len(rare_issues)}")
    print(f"Complaints affected: {affected_rows:,}")
    print(f"Percentage of dataset: {affected_rows / total_rows * 100:.2f}%")

print("\n========== VALIDATION COMPLETED ==========")
