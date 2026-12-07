"""Build the drift reference profile for one dataset version.

The profile describes the TRAINING rows (length, word count, Product mix) and
is saved to src/monitoring/profiles/drift_profile_<version>.json. The API picks
the file that matches the dataset version of the model it serves.

    python scripts/build_drift_profile.py --dataset-version v1
    python scripts/build_drift_profile.py --dataset-version v2
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.monitoring.drift import PROFILE_DIR, build_profile  # noqa: E402

ID, PRODUCT, TEXT = "Complaint ID", "Product", "Consumer complaint narrative"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True, help="for example v1 or v2")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_ids = set(pd.read_csv(data_dir / "splits" / "product_train_ids.csv")[ID])
    frame = pd.read_csv(
        data_dir / "processed" / f"complaints_{args.dataset_version}.csv",
        usecols=[ID, PRODUCT, TEXT],
    )
    frame = frame[frame[ID].isin(train_ids)].dropna(subset=[TEXT, PRODUCT])

    profile = build_profile(frame[TEXT], frame[PRODUCT], args.dataset_version)

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    target = PROFILE_DIR / f"drift_profile_{args.dataset_version}.json"
    target.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    print(f"Training rows used: {profile['n_rows']:,}")
    print("Products:", profile["features"]["product_share"]["categories"])
    print("Saved", target)


if __name__ == "__main__":
    main()
