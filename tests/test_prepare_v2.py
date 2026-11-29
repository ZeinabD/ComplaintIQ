import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.data import prepare_v2  # noqa: E402
import synth  # noqa: E402

N = 3000


@pytest.fixture
def project(tmp_path):
    """A miniature repo: v1 dataset, split files, split_summary.json and the grouping config."""
    df = synth.make_frame(n=N)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "splits").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    df.to_csv(tmp_path / "data" / "processed" / "complaints_v1.csv", index=False)

    eligible = sorted(set(df["Issue"]) - {"Rare thing"})
    elig_df = df[df["Issue"].isin(eligible)]
    ids = np.random.default_rng(3).permutation(elig_df["Complaint ID"].to_numpy())
    a, b = int(len(ids) * 0.7), int(len(ids) * 0.85)
    parts = {"train": ids[:a], "validation": ids[a:b], "holdout": ids[b:]}
    for split, arr in parts.items():
        pd.DataFrame({"Complaint ID": arr}).to_csv(tmp_path / "data" / "splits" / f"issue_{split}_ids.csv", index=False)
    summary = {
        "eligible_issue_categories": eligible,
        "eligible_issue_count": len(eligible),
        "issue": {s: {"rows": int(len(arr))} for s, arr in parts.items()},
    }
    (tmp_path / "data" / "splits" / "split_summary.json").write_text(json.dumps(summary))

    cfg = yaml.safe_load((ROOT / "configs" / "issue_groups.yaml").read_text())
    cfg["min_train_count"] = 60
    (tmp_path / "configs" / "issue_groups.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path, df, parts


def test_v2_adds_group_column_without_dropping_rows(project, capsys):
    root, v1, parts = project
    prepare_v2.main(root=root, expected_rows=N)
    v2 = pd.read_csv(root / "data" / "processed" / "complaints_v2.csv")
    assert len(v2) == len(v1) and set(v1.columns) <= set(v2.columns)
    assert {"Issue_eligible", "Issue_group"} <= set(v2.columns)
    assert not v2["Issue_group"].isna().any()
    # variants merged, rare/ineligible issue bucketed
    g = v2.groupby("Issue")["Issue_group"].first()
    assert g["Closing your account"] == "Closing an account"
    assert g["Rare thing"] == "Other"
    assert (v2.loc[v2["Issue"] == "Rare thing", "Issue_eligible"] == False).all()  # noqa: E712
    assert "Other" in capsys.readouterr().out


def test_group_map_comes_from_training_rows_only(project):
    root, v1, parts = project
    prepare_v2.main(root=root, expected_rows=N)
    gm = json.loads((root / "artifacts" / "issue_group_map.json").read_text())
    assert sum(gm["train_group_counts"].values()) == len(parts["train"])
    assert gm["groups"][-1] == "Other"
    assert set(gm["mapping"]) <= set(v1["Issue"])


def test_every_eval_group_exists_in_training(project):
    root, _, parts = project
    prepare_v2.main(root=root, expected_rows=N)
    v2 = pd.read_csv(root / "data" / "processed" / "complaints_v2.csv").set_index("Complaint ID")
    train_groups = set(v2.loc[parts["train"], "Issue_group"])
    for split in ("validation", "holdout"):
        assert set(v2.loc[parts[split], "Issue_group"]) <= train_groups


def test_output_is_deterministic(project):
    root, _, _ = project
    prepare_v2.main(root=root, expected_rows=N)
    first = (root / "data" / "processed" / "complaints_v2.csv").read_bytes()
    first_map = (root / "artifacts" / "issue_group_map.json").read_bytes()
    prepare_v2.main(root=root, expected_rows=N)
    assert (root / "data" / "processed" / "complaints_v2.csv").read_bytes() == first
    assert (root / "artifacts" / "issue_group_map.json").read_bytes() == first_map


def test_unexpected_row_count_and_bad_summary_are_rejected(project):
    root, _, _ = project
    with pytest.raises(ValueError, match="Unexpected number of records"):
        prepare_v2.main(root=root, expected_rows=N + 1)
    summary_path = root / "data" / "splits" / "split_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["eligible_issue_count"] += 1
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="count does not match"):
        prepare_v2.main(root=root, expected_rows=N)
