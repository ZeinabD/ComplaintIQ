"""Validate a dataset release before training (step 1 of the CT workflow).

A failure (exit code 1) must stop the CT run before any model, registry or
deployment change. Assumes your current layout:

    data/processed/complaints_v2.csv          master table
    data/splits/{product,issue}_{train,validation,holdout}_ids.csv

Checks: required columns; no nulls or empty narratives; unique Complaint IDs; parsable
dates; split files exist, contain no repeated IDs, exist in the master table, and do
not overlap; coverage of the expected rows; chronology (every train/validation row is
older than every holdout row); evaluation labels all seen in training; Issue_group
consistent with the frozen group map; and (optionally) near-duplicate narratives
shared between holdout and training, which inflate scores.

    python -m src.data.validate_release \
        --data data/processed/complaints_v2.csv --splits-dir data/splits \
        --group-map artifacts/issue_group_map.json --check-text-duplicates \
        --report reports/validation/v2_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TASKS = ("product", "issue")
SPLITS = ("train", "validation", "holdout")


def _ids(path: Path, id_col: str):
    df = pd.read_csv(path)
    col = id_col if id_col in df.columns else df.columns[0]
    return df[col]


def _text_hash(s: pd.Series) -> pd.Series:
    norm = s.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.util.hash_pandas_object(norm, index=False)


def validate_release(
    data_path,
    splits_dir,
    *,
    group_map_path=None,
    id_col="Complaint ID",
    date_col="Date received",
    product_col="Product",
    issue_col="Issue",
    text_col="Consumer complaint narrative",
    group_col="Issue_group",
    eligible_col="Issue_eligible",
    pattern="{task}_{split}_ids.csv",
    check_text_duplicates=False,
    max_dup_rate=0.02,
) -> dict:
    errors, warnings = [], []
    stats = {}

    header = list(pd.read_csv(data_path, nrows=0).columns)
    required = [id_col, date_col, product_col, issue_col, text_col]
    group_map = None
    if group_map_path:
        group_map = json.loads(Path(group_map_path).read_text(encoding="utf-8"))
        required.append(group_col)
    missing = [c for c in required if c not in header]
    if missing:
        return {"ok": False, "errors": [f"missing required columns: {missing}"], "warnings": [], "stats": {}}

    usecols = list(required) + ([eligible_col] if eligible_col in header else [])
    df = pd.read_csv(data_path, usecols=usecols)
    stats["rows"] = int(len(df))

    # ---- required values
    for col in required:
        n = int(df[col].isna().sum())
        if n:
            errors.append(f"{n} null values in '{col}'")
    empty = int(df[text_col].fillna("").astype(str).str.strip().eq("").sum())
    if empty:
        errors.append(f"{empty} empty narratives")
    dup_ids = int(df[id_col].duplicated().sum())
    if dup_ids:
        errors.append(f"{dup_ids} duplicate {id_col} values")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    bad_dates = int(df[date_col].isna().sum())
    if bad_dates:
        errors.append(f"{bad_dates} unparsable dates")

    # ---- group column consistent with the frozen map
    if group_map is not None:
        expected = df[issue_col].map(group_map["mapping"]).fillna(group_map["other_label"])
        mismatches = int((expected != df[group_col]).sum())
        if mismatches:
            errors.append(f"{mismatches} rows where {group_col} disagrees with the group map")
        unknown_groups = set(df[group_col].dropna()) - set(group_map["groups"])
        if unknown_groups:
            errors.append(f"{group_col} contains labels outside the map: {sorted(unknown_groups)[:5]}")

    # ---- splits
    master_ids = set(df[id_col])
    label_cols = {"product": [product_col], "issue": [issue_col]}
    if group_map is not None:
        label_cols["issue"].append(group_col)
    indexed = df.set_index(id_col)

    for task in TASKS:
        split_ids = {}
        for split in SPLITS:
            path = Path(splits_dir) / pattern.format(task=task, split=split)
            if not path.exists():
                errors.append(f"missing split file: {path}")
                continue
            ids = _ids(path, id_col)
            if ids.duplicated().any():
                errors.append(f"{task}/{split}: repeated IDs inside the file")
            unknown = set(ids) - master_ids
            if unknown:
                errors.append(f"{task}/{split}: {len(unknown)} IDs not in the master table")
            split_ids[split] = set(ids) & master_ids
            stats[f"{task}_{split}_rows"] = int(len(ids))
        if len(split_ids) < len(SPLITS):
            continue

        for a, b in (("train", "validation"), ("train", "holdout"), ("validation", "holdout")):
            overlap = split_ids[a] & split_ids[b]
            if overlap:
                errors.append(f"{task}: {len(overlap)} IDs appear in both {a} and {b}")

        union = set().union(*split_ids.values())
        if task == "product":
            expected_ids = master_ids
        elif eligible_col in df.columns:
            expected_ids = set(df.loc[df[eligible_col].astype(str).str.lower() == "true", id_col])
        else:
            expected_ids = None
            warnings.append("no Issue_eligible column: issue split coverage not checked")
        if expected_ids is not None and union != expected_ids:
            errors.append(
                f"{task}: splits cover {len(union)} rows but {len(expected_ids)} were expected "
                f"({len(expected_ids - union)} missing, {len(union - expected_ids)} unexpected)"
            )

        dev_dates = indexed.loc[list(split_ids["train"] | split_ids["validation"]), date_col]
        hold_dates = indexed.loc[list(split_ids["holdout"]), date_col]
        if len(dev_dates) and len(hold_dates) and dev_dates.max() >= hold_dates.min():
            errors.append(
                f"{task}: chronology violated, newest train/validation date {dev_dates.max().date()} "
                f"is not before the oldest holdout date {hold_dates.min().date()}"
            )

        for col in label_cols[task]:
            train_labels = set(indexed.loc[list(split_ids["train"]), col])
            for split in ("validation", "holdout"):
                unseen = set(indexed.loc[list(split_ids[split]), col]) - train_labels
                if unseen:
                    errors.append(f"{task}/{split}: labels never seen in training ({col}): {sorted(unseen)[:5]}")

        if check_text_duplicates:
            hashes = pd.Series(_text_hash(df[text_col]).to_numpy(), index=df[id_col].to_numpy())
            seen = set(hashes.loc[list(split_ids["train"] | split_ids["validation"])])
            hold = hashes.loc[list(split_ids["holdout"])]
            rate = float(hold.isin(seen).mean()) if len(hold) else 0.0
            stats[f"{task}_holdout_text_duplicate_rate"] = rate
            if rate > max_dup_rate:
                warnings.append(
                    f"{task}: {rate:.2%} of holdout narratives also appear in train/validation "
                    f"(threshold {max_dup_rate:.0%}); scores may be inflated"
                )

    return {"ok": not errors, "errors": errors, "warnings": warnings, "stats": stats}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--group-map")
    ap.add_argument("--check-text-duplicates", action="store_true")
    ap.add_argument("--max-dup-rate", type=float, default=0.02)
    ap.add_argument("--report", default="")
    args = ap.parse_args(argv)

    report = validate_release(
        args.data, args.splits_dir, group_map_path=args.group_map,
        check_text_duplicates=args.check_text_duplicates, max_dup_rate=args.max_dup_rate,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
