"""Build and apply the ComplaintIQ Issue grouping (dataset v2 "corrected labels").

Library use (e.g. inside prepare_v2.py):

    from src.data.issue_groups import load_config, build_group_map, apply_group_map
    cfg = load_config("configs/issue_groups.yaml")
    group_map = build_group_map(train_issue_series, cfg)
    df["Issue_group"] = apply_group_map(df["Issue"], group_map)

CLI (writes the frozen map and a review table for the team to approve):

    python -m src.data.issue_groups \
        --data data/processed/complaints_v2.csv \
        --train-ids data/splits/issue_train_ids.csv \
        --out artifacts/issue_group_map.json \
        --review reports/issue_groups/review_table.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def load_config(path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("merge_map", {})
    cfg.setdefault("extra_merges", {})
    if cfg["extra_merges"] is None:
        cfg["extra_merges"] = {}
    return cfg


def canonical_issue(issue: str, cfg: dict) -> str:
    """Apply variant merges, then extra merges (extra_merges may point at canonical names)."""
    name = cfg["merge_map"].get(issue, issue)
    return cfg["extra_merges"].get(name, cfg["extra_merges"].get(issue, name))


def build_group_map(train_issues: pd.Series, cfg: dict) -> dict:
    """Derive the frozen raw-issue -> group map from TRAINING labels only."""
    other = cfg["other_label"]
    min_count = int(cfg["min_train_count"])

    raw_counts = train_issues.value_counts()
    canon = pd.Series(
        {raw: canonical_issue(raw, cfg) for raw in raw_counts.index}, dtype="object"
    )
    canon_counts = raw_counts.groupby(canon).sum().sort_values(ascending=False)

    kept = sorted(name for name, n in canon_counts.items() if n >= min_count and name != other)
    groups = kept + [other]

    mapping = {}
    for raw in raw_counts.index:
        name = canonical_issue(raw, cfg)
        mapping[raw] = name if name in kept else other

    return {
        "config_version": cfg.get("version"),
        "min_train_count": min_count,
        "other_label": other,
        "groups": groups,
        "mapping": dict(sorted(mapping.items())),
        "train_group_counts": {
            g: int(sum(raw_counts[r] for r, grp in mapping.items() if grp == g)) for g in groups
        },
    }


def apply_group_map(issues: pd.Series, group_map: dict) -> pd.Series:
    """Map raw Issue strings to groups. Issues never seen in training become 'Other'."""
    other = group_map["other_label"]
    return issues.map(group_map["mapping"]).fillna(other)


def review_table(train_issues: pd.Series, group_map: dict) -> pd.DataFrame:
    counts = train_issues.value_counts()
    rows = [
        {
            "raw_issue": raw,
            "group": grp,
            "train_count": int(counts.get(raw, 0)),
            "renamed": raw != grp,
        }
        for raw, grp in group_map["mapping"].items()
    ]
    return (
        pd.DataFrame(rows)
        .sort_values(["group", "train_count"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _read_ids(path: Path, id_col: str) -> pd.Series:
    ids = pd.read_csv(path)
    col = id_col if id_col in ids.columns else ids.columns[0]
    return ids[col]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="master CSV (e.g. data/processed/complaints_v2.csv)")
    ap.add_argument("--train-ids", required=True, help="Issue TRAIN split ID file")
    ap.add_argument("--config", default="configs/issue_groups.yaml")
    ap.add_argument("--id-col", default="Complaint ID")
    ap.add_argument("--issue-col", default="Issue")
    ap.add_argument("--out", default="artifacts/issue_group_map.json")
    ap.add_argument("--review", default="reports/issue_groups/review_table.csv")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    df = pd.read_csv(args.data, usecols=[args.id_col, args.issue_col])
    train_ids = set(_read_ids(Path(args.train_ids), args.id_col))
    train_issues = df.loc[df[args.id_col].isin(train_ids), args.issue_col]
    if train_issues.empty:
        raise SystemExit("No training rows matched the ID file; check --id-col and --train-ids.")

    group_map = build_group_map(train_issues, cfg)
    table = review_table(train_issues, group_map)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.review).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(group_map, fh, indent=2, sort_keys=True, ensure_ascii=False)
    table.to_csv(args.review, index=False)

    n_groups = len(group_map["groups"])
    other_share = group_map["train_group_counts"][group_map["other_label"]] / len(train_issues)
    print(f"{len(group_map['mapping'])} raw issues -> {n_groups} groups "
          f"(incl. {group_map['other_label']!r}, {other_share:.2%} of training rows)")
    print(f"Map:    {args.out}\nReview: {args.review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
