import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.analysis import issue_diagnostics  # noqa: E402
from src.data import issue_groups  # noqa: E402
import synth  # noqa: E402

TEXT = "Consumer complaint narrative"


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ws")
    df = synth.make_frame(n=4000)
    df.to_csv(tmp / "data.csv", index=False)
    train, val, _ = synth.split_ids(len(df))
    pd.DataFrame({"Complaint ID": train}).to_csv(tmp / "train_ids.csv", index=False)
    pd.DataFrame({"Complaint ID": val}).to_csv(tmp / "val_ids.csv", index=False)

    cfg = yaml.safe_load((ROOT / "configs" / "issue_groups.yaml").read_text())
    cfg["min_train_count"] = 60  # synthetic data is small
    (tmp / "groups.yaml").write_text(yaml.safe_dump(cfg))
    return tmp, df, train


def test_grouping_merges_variants_and_buckets_rare(workspace):
    tmp, df, _ = workspace
    rc = issue_groups.main([
        "--data", str(tmp / "data.csv"), "--train-ids", str(tmp / "train_ids.csv"),
        "--config", str(tmp / "groups.yaml"),
        "--out", str(tmp / "map.json"), "--review", str(tmp / "review.csv"),
    ])
    assert rc == 0
    gm = json.loads((tmp / "map.json").read_text())
    assert gm["mapping"]["Closing your account"] == "Closing an account"
    assert gm["mapping"]["Trouble using the card"] == "Trouble using your card"
    assert gm["mapping"]["Rare thing"] == gm["other_label"]
    assert gm["groups"][-1] == gm["other_label"]
    assert len(set(gm["groups"])) == len(gm["groups"])
    # every raw issue maps to exactly one known group
    assert set(gm["mapping"].values()) <= set(gm["groups"])
    review = pd.read_csv(tmp / "review.csv")
    assert set(review.columns) == {"raw_issue", "group", "train_count", "renamed"}
    # unseen issues at inference fall into Other
    mapped = issue_groups.apply_group_map(pd.Series(["Never seen", "Fraud or scam"]), gm)
    assert list(mapped) == [gm["other_label"], "Fraud or scam"]


def test_grouping_uses_training_rows_only(workspace):
    tmp, df, train = workspace
    cfg = yaml.safe_load((tmp / "groups.yaml").read_text())
    train_issues = df.loc[df["Complaint ID"].isin(train), "Issue"]
    gm = issue_groups.build_group_map(train_issues, cfg)
    assert sum(gm["train_group_counts"].values()) == len(train_issues)


def test_diagnostics_end_to_end(workspace):
    tmp, df, train = workspace
    train_df = df[df["Complaint ID"].isin(train)]
    issue_lr = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=300)).fit(
        train_df[TEXT], train_df["Issue"]
    )
    issue_svc = make_pipeline(TfidfVectorizer(), LinearSVC()).fit(train_df[TEXT], train_df["Issue"])
    prod = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=300)).fit(
        train_df[TEXT], train_df["Product"]
    )
    for name, m in {"lr": issue_lr, "svc": issue_svc, "prod": prod}.items():
        joblib.dump(m, tmp / f"{name}.joblib")

    out = tmp / "diag"
    rc = issue_diagnostics.main([
        "--data", str(tmp / "data.csv"),
        "--issue-val-ids", str(tmp / "val_ids.csv"),
        "--issue-train-ids", str(tmp / "train_ids.csv"),
        "--group-map", str(tmp / "map.json"),
        "--product-model", str(tmp / "prod.joblib"),
        "--issue-model", f"lr={tmp / 'lr.joblib'}",
        "--issue-model", f"svc={tmp / 'svc.joblib'}",
        "--out-dir", str(out), "--min-pair-count", "3",
    ])
    assert rc == 0
    s = pd.read_csv(out / "summary.csv")
    assert set(s["variant"]) == set(issue_diagnostics.VARIANTS)
    assert set(s["level"]) == {"issue", "group"}
    assert set(s["model"]) == {"lr", "svc"}
    assert set(s.loc[s["model"] == "svc", "score_kind"]) == {"softmax_of_scores"}
    for f in ("per_class_lr.csv", "confused_pairs_lr.csv", "issue_product_pairs.csv"):
        assert (out / f).exists()

    def get(model, variant, level, col):
        return s[(s.model == model) & (s.variant == variant) & (s.level == level)][col].iloc[0]

    # top-3 can never be below top-1; grouping cannot hurt accuracy for merged variants
    assert get("lr", "raw", "issue", "top3") >= get("lr", "raw", "issue", "accuracy")
    assert get("lr", "raw", "group", "accuracy") >= get("lr", "raw", "issue", "accuracy") - 1e-9
    # the oracle product is an upper bound on what product-aware decoding can do
    assert get("lr", "oracle_product", "issue", "accuracy") >= get("lr", "raw", "issue", "accuracy") - 0.01
    # no complaint text may leak into reports
    for f in out.glob("*.csv"):
        assert "noise" not in f.read_text()


def test_load_model_falls_back_to_local_artifact_folder(tmp_path, monkeypatch):
    """Stale artifact paths in mlflow.db must not stop the diagnostics."""
    import types

    run_id = "abc123"
    root = tmp_path / "mlartifacts" / "models"
    mine = root / "m-1" / "artifacts"
    other = root / "m-2" / "artifacts"
    for d, rid in ((mine, run_id), (other, "zzz999")):
        d.mkdir(parents=True)
        (d / "MLmodel").write_text(f"artifact_path: model\nrun_id: {rid}\n")

    loaded = []

    class FakeSklearn:
        @staticmethod
        def load_model(uri):
            loaded.append(str(uri))
            if str(uri).startswith("runs:/"):
                raise RuntimeError("No such artifact: 'MLmodel'")
            return "MODEL"

    fake_mlflow = types.ModuleType("mlflow")
    fake_mlflow.sklearn = FakeSklearn
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.sklearn", FakeSklearn)
    art = str(tmp_path / "mlartifacts")

    assert issue_diagnostics.find_local_model_dirs(run_id, art) == [mine]
    assert issue_diagnostics.load_model(f"runs:/{run_id}/model", art) == "MODEL"
    assert loaded[-1] == str(mine)                         # fell back to the right folder
    assert issue_diagnostics.load_model(str(other), art) == "MODEL"   # direct folder path works
    with pytest.raises(RuntimeError):                      # unknown run: original error surfaces
        issue_diagnostics.load_model("runs:/nomatch/model", art)
