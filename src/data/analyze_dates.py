
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaints_v1.csv"
)

df = pd.read_csv(DATA_PATH)

# Parse complaint dates
df["Date received"] = pd.to_datetime(
    df["Date received"],
    errors="coerce"
)

print("========== DATE ANALYSIS ==========")

print(f"Total rows: {len(df):,}")
print(f"Invalid dates: {df['Date received'].isna().sum():,}")

df = df.dropna(subset=["Date received"])

print(f"Date range: {df['Date received'].min()}")
print(f"           {df['Date received'].max()}")

# Distribution by year
print("\n========== YEARLY DISTRIBUTION ==========")

yearly = df.groupby(
    df["Date received"].dt.year
).size()

print(yearly.to_string())

# Distribution by month
print("\n========== MONTHLY DISTRIBUTION ==========")

monthly = df.groupby(
    df["Date received"].dt.to_period("M")
).size()

print(monthly.to_string())

# Approximate chronological 80/20 boundary
df = df.sort_values("Date received").reset_index(drop=True)

boundary_index = int(len(df) * 0.80)
cutoff_date = df.loc[boundary_index, "Date received"]

development = df[df["Date received"] < cutoff_date]
holdout = df[df["Date received"] >= cutoff_date]

print("\n========== PROPOSED CHRONOLOGICAL SPLIT ==========")
print(f"Cutoff date: {cutoff_date}")

print(f"\nDevelopment rows: {len(development):,}")
print(f"Holdout rows: {len(holdout):,}")

print(
    f"Development percentage: "
    f"{len(development) / len(df) * 100:.2f}%"
)

print(
    f"Holdout percentage: "
    f"{len(holdout) / len(df) * 100:.2f}%"
)

# Check issue distribution in each period
print("\n========== ISSUE DISTRIBUTION ==========")

development_issues = development["Issue"].value_counts()
holdout_issues = holdout["Issue"].value_counts()

comparison = pd.DataFrame({
    "Development": development_issues,
    "Holdout": holdout_issues,
}).fillna(0).astype(int)

print("\nIssues with fewer than 100 development examples:")
print((comparison["Development"] < 100).sum())

print("\nIssues missing from development data:")
print((comparison["Development"] == 0).sum())

print("\nIssues missing from holdout data:")
print((comparison["Holdout"] == 0).sum())

print("\n========== PRODUCT DISTRIBUTION ==========")

print("\nProducts in development:")
print(development["Product"].value_counts().to_string())

print("\nProducts in holdout:")
print(holdout["Product"].value_counts().to_string())


print("\n========== ISSUE CATEGORY DIAGNOSTICS ==========")

# Identify issues absent from holdout
missing_holdout = comparison[
    comparison["Holdout"] == 0
]

print("\nIssues absent from holdout:")
print(missing_holdout[["Development"]].to_string())

# Show all issues with fewer than 100 development examples
rare_development = comparison[
    comparison["Development"] < 100
].sort_values("Development")

print("\nIssues with fewer than 100 development examples:")
print(rare_development.to_string())

# Check how many issues meet our proposed threshold
eligible_issues = comparison[
    comparison["Development"] >= 100
]

print(
    f"\nIssue categories eligible for initial model: "
    f"{len(eligible_issues)}"
)

print(
    f"Complaints in eligible development categories: "
    f"{comparison.loc[eligible_issues.index, 'Development'].sum():,}"
)

print("\n========== ANALYSIS COMPLETED ==========")
