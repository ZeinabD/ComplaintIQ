import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.validate_release import validate_release  # noqa: E402
from src.tracking import reproducibility as tracking  # noqa: E402
from src.registry.promotion import PromotionDecision  # noqa: E402

GROUPS = {
    "other_label": "Other",
    "groups": ["Fees", "Fraud", "Other"],
    "mapping": {"Fees": "Fees", "Fraud": "Fraud", "Rare": "Other"},
}


def build_release(tmp: Path, n=600):
    """Dev rows dated 2019-2020, holdout dated 2021; a valid release by construction."""
    rng = np.random.default_rng(1)
    issues = rng.choice(["Fees", "Fraud", "Rare"], size=n, p=[0.45, 0.45, 0.10])
    dates = np.where(
        np.arange(n) < int(n * 0.8),
        pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D"),
        pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
    )
    df = pd.DataFrame({
        "Complaint ID": np.arange(1, n + 1),
        "Date received": pd.to_datetime(dates).strftime("%Y-%m-%d"),
        "Product": rng.choice(["P1", "P2"], size=n),
        "Issue": issues,
        "Consumer complaint narrative": [f"unique complaint text number {i} about money" for i in range(n)],
    })
    df["Issue_group"] = df["Issue"].map(GROUPS["mapping"])
    df["Issue_eligible"] = True
    dev = np.array(df.index[: int(n * 0.8)])
    hold = np.array(df.index[int(n * 0.8):])
    rng.shuffle(dev)
    cut = int(len(dev) * 0.8)
    parts = {"train": dev[:cut], "validation": dev[cut:], "holdout": hold}
    (tmp / "splits").mkdir()
    for task in ("product", "issue"):
        for split, idx in parts.items():
            pd.DataFrame({"Complaint ID": df.loc[idx, "Complaint ID"]}).to_csv(
                tmp / "splits" / f"{task}_{split}_ids.csv", index=False)
    df.to_csv(tmp / "master.csv", index=False)
    (tmp / "map.json").write_text(json.dumps(GROUPS))
    return df


def check(tmp, **kw):
    return validate_release(tmp / "master.csv", tmp / "splits", group_map_path=tmp / "map.json", **kw)


@pytest.fixture
def release(tmp_path):
    build_release(tmp_path)
    return tmp_path


def test_clean_release_passes(release):
    r = check(release, check_text_duplicates=True)
    assert r["ok"], r["errors"]
    assert r["stats"]["rows"] == 600 and r["stats"]["product_holdout_rows"] == 120


def test_overlap_between_train_and_holdout_fails(release):
    train = pd.read_csv(release / "splits" / "product_train_ids.csv")
    hold = pd.read_csv(release / "splits" / "product_holdout_ids.csv")
    pd.concat([hold, train.head(3)]).to_csv(release / "splits" / "product_holdout_ids.csv", index=False)
    r = check(release)
    assert not r["ok"] and any("both train and holdout" in e for e in r["errors"])


def test_holdout_older_than_training_fails(release):
    df = pd.read_csv(release / "master.csv")
    df.loc[df["Complaint ID"] == 590, "Date received"] = "2019-01-02"  # a holdout row now predates dev
    df.to_csv(release / "master.csv", index=False)
    r = check(release)
    assert not r["ok"] and any("chronology violated" in e for e in r["errors"])


def test_label_unseen_in_training_fails(release):
    df = pd.read_csv(release / "master.csv")
    hold_ids = pd.read_csv(release / "splits" / "product_holdout_ids.csv")["Complaint ID"]
    df.loc[df["Complaint ID"] == hold_ids.iloc[0], "Product"] = "NeverSeen"
    df.to_csv(release / "master.csv", index=False)
    r = check(release)
    assert not r["ok"] and any("never seen in training" in e for e in r["errors"])


def test_group_column_must_match_the_frozen_map(release):
    df = pd.read_csv(release / "master.csv")
    df.loc[0, "Issue_group"] = "Fraud" if df.loc[0, "Issue"] == "Fees" else "Fees"
    df.to_csv(release / "master.csv", index=False)
    r = check(release)
    assert not r["ok"] and any("disagrees with the group map" in e for e in r["errors"])


def test_empty_narrative_duplicate_id_and_missing_split_file_fail(release):
    df = pd.read_csv(release / "master.csv")
    df.loc[3, "Consumer complaint narrative"] = "   "
    df.loc[5, "Complaint ID"] = df.loc[4, "Complaint ID"]
    df.to_csv(release / "master.csv", index=False)
    (release / "splits" / "issue_validation_ids.csv").unlink()
    errors = " | ".join(check(release)["errors"])
    assert "empty narratives" in errors
    assert "duplicate Complaint ID" in errors
    assert "missing split file" in errors


def test_missing_required_column_stops_early(release):
    df = pd.read_csv(release / "master.csv").drop(columns=["Product"])
    df.to_csv(release / "master.csv", index=False)
    r = check(release)
    assert not r["ok"] and "missing required columns" in r["errors"][0]


def test_text_duplicates_between_holdout_and_training_warn(release):
    df = pd.read_csv(release / "master.csv")
    hold_ids = pd.read_csv(release / "splits" / "product_holdout_ids.csv")["Complaint ID"]
    train_ids = pd.read_csv(release / "splits" / "product_train_ids.csv")["Complaint ID"]
    text = df.loc[df["Complaint ID"] == train_ids.iloc[0], "Consumer complaint narrative"].iloc[0]
    for hid in hold_ids.iloc[:20]:
        df.loc[df["Complaint ID"] == hid, "Consumer complaint narrative"] = text.upper()
    df.to_csv(release / "master.csv", index=False)
    r = check(release, check_text_duplicates=True)
    assert r["ok"]  # a warning, not an error
    assert any("also appear in train/validation" in w for w in r["warnings"])


# ------------------------------------------------------------------ tracking
class FakeMlflow:
    def __init__(self):
        self.params, self.tags, self.metrics, self.dicts = {}, {}, {}, {}

    def log_param(self, k, v): self.params[k] = v
    def set_tag(self, k, v): self.tags[k] = v
    def log_metric(self, k, v): self.metrics[k] = v
    def log_dict(self, d, name): self.dicts[name] = d


def test_log_reproducibility_records_sha_version_and_dvc_hashes(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.txt").write_text("x")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "init"], check=True)
    sha = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    (tmp_path / "dvc.lock").write_text(
        "schema: '2.0'\nstages:\n  prepare:\n    cmd: x\n    outs:\n"
        "    - path: data/processed/complaints_v1.csv\n      md5: aaa111\n      size: 5\n"
        "  split:\n    cmd: y\n    outs:\n    - path: data/splits\n      md5: bbb222.dir\n      nfiles: 6\n")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "raw.csv.dvc").write_text(
        "outs:\n- md5: ccc333\n  size: 9\n  path: raw.csv\n")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "model.pkl.dvc").write_text("outs:\n- md5: ddd444\n  path: model.pkl\n")

    m = FakeMlflow()
    logged = tracking.log_reproducibility(m, "v2", repo_root=tmp_path)
    assert m.params["git_commit"] == sha and m.params["dataset_version"] == "v2"
    assert m.params["dvc_hash.data/processed/complaints_v1.csv"] == "aaa111"
    assert m.params["dvc_hash.data/splits"] == "bbb222.dir"
    assert m.params["dvc_hash.data/raw/raw.csv"] == "ccc333"
    assert not any("model.pkl" in k for k in logged)       # outside the data/ prefix
    # dvc.lock and the .dvc files were created after the commit, so the tree is dirty
    assert m.tags["git_dirty"] == "true" and m.tags["dataset_version"] == "v2"


def test_sha_falls_back_to_github_env_outside_a_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "deadbeef")
    assert tracking.git_sha(tmp_path / "not_a_repo") == "deadbeef"


def test_log_promotion_decision_records_outcome_and_versions():
    m = FakeMlflow()
    d = PromotionDecision(False, ["improvement +0.0020 is below the required minimum 0.0100"],
                          "primary_score", 0.602, 0.600, False)
    tracking.log_promotion_decision(m, d, champion_version=3, candidate_version=4, new_champion_version=3)
    assert m.tags["promotion.decision"] == "retained"
    assert m.tags["registry.champion_before"] == "3" and m.tags["registry.champion_after"] == "3"
    assert m.metrics == {"candidate_primary": 0.602, "champion_primary": 0.6}
    assert m.dicts["promotion_decision.json"]["promote"] is False
