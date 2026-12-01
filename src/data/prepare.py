
from pathlib import Path

import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CCDB_Export_2_May_2018_through_April_2021.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaints_v1.csv"
)


# Columns needed for ComplaintIQ
SELECTED_COLUMNS = [
    "Complaint ID",
    "Date received",
    "Product",
    "Issue",
    "Consumer complaint narrative",
]


def prepare_dataset():
    """Prepare the initial clean CFPB dataset."""

    print("Loading raw dataset...")

    df = pd.read_csv(
        RAW_DATA_PATH,
        usecols=SELECTED_COLUMNS,
        low_memory=False
    )

    print(f"Original rows: {len(df):,}")

    # Keep complaints with a narrative
    df = df.dropna(
        subset=["Consumer complaint narrative"]
    )

    # Keep complaints with both prediction labels
    df = df.dropna(
        subset=["Product", "Issue"]
    )

    # Remove duplicate complaint IDs
    df = df.drop_duplicates(
        subset=["Complaint ID"]
    )

    # Normalize whitespace in narratives
    narrative_column = "Consumer complaint narrative"

    df[narrative_column] = (
        df[narrative_column]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    # Remove empty narratives
    df = df[df[narrative_column] != ""]

    # Save prepared dataset
    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print("\nDataset preparation completed!")
    print(f"Final rows: {len(df):,}")
    print(f"Products: {df['Product'].nunique()}")
    print(f"Issues: {df['Issue'].nunique()}")
    print(f"Saved to: {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    prepare_dataset()
