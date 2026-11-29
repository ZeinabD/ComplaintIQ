import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.models.predictor import ComplaintIQPredictor  # noqa: E402
from src.registry import evaluate, registry_ops, retrain_rule  # noqa: E402
from src.registry.log_decision import log_ct_decisions  # noqa: E402
from src.registry.promotion import PromotionRule, decide_promotion  # noqa: E402
from src.training import train  # noqa: E402
from src.training.data import detect_issue_labels, load_frames, load_group_map  # noqa: E402
from test_model_and_training import CFG, FakeClient, project, trainable  # noqa: E402,F401  (fixtures)

RULE = PromotionRule("primary_score", quality_floor=0.62, min_improvement=0.005)


# ----------------------------------------------------------------------------- retrain rule
def test_first_release_trains():
    d = retrain_rule.decide_retrain("v1", None, None, RULE)
    assert d.retrain and d.trigger == "first_release"


def test_new_dataset_version_trains_even_when_the_champion_is_healthy():
    d = retrain_rule.decide_retrain("v2", "v1", {"primary_score": 0.80}, RULE)
    assert d.retrain and d.trigger == "new_dataset_version" and "v1" in d.reasons[0]


def test_same_version_and_healthy_champion_does_not_train():
    d = retrain_rule.decide_retrain("v2", "v2", {"primary_score": 0.67}, RULE)
    assert not d.retrain and d.trigger == "none"


def test_same_version_but_champion_below_floor_trains():
    d = retrain_rule.decide_retrain("v2", "v2", {"primary_score": 0.50}, RULE)
    assert d.retrain and d.trigger == "performance_drop"


def test_floor_is_inclusive_and_direction_is_respected():
    assert not retrain_rule.decide_retrain("v2", "v2", {"primary_score": 0.62}, RULE).retrain
    lower_better = PromotionRule("loss", quality_floor=0.5, min_improvement=0.01, higher_is_better=False)
    assert retrain_rule.decide_retrain("v2", "v2", {"loss": 0.9}, lower_better).trigger == "performance_drop"
    assert not retrain_rule.decide_retrain("v2", "v2", {"loss": 0.3}, lower_better).retrain


@pytest.mark.parametrize("metrics", [None, {}, {"primary_score": float("nan")}, {"primary_score": "0.7"}])
def test_missing_or_bad_champion_metrics_train_on_the_safe_side(metrics):
    d = retrain_rule.decide_retrain("v2", "v2", metrics, RULE, has_champion=True)
    assert d.retrain and d.trigger == "metrics_unavailable"


def test_retrain_cli_writes_github_output(tmp_path, monkeypatch):
    rule = tmp_path / "rule.yaml"
    rule.write_text("primary_metric: primary_score\nquality_floor: 0.62\nmin_improvement: 0.005\n")
    (tmp_path / "champ.json").write_text(json.dumps({"primary_score": 0.7}))
    gh = tmp_path / "gh"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))
    retrain_rule.main(["--selected-version", "v2", "--champion-dataset-version", "v1",
                       "--champion-metrics", str(tmp_path / "champ.json"), "--rule", str(rule),
                       "--out", str(tmp_path / "out.json")])
    assert "retrain=true" in gh.read_text() and "retrain_trigger=new_dataset_version" in gh.read_text()
    retrain_rule.main(["--selected-version", "v1", "--rule", str(rule)])        # no champion at all
    assert gh.read_text().count("retrain_trigger=first_release") == 1


# ----------------------------------------------------------------------------- registry info
def test_dataset_version_of_a_model_version_comes_from_its_run():
    class C(FakeClient):
        def get_model_version(self, name, version):
            return type("MV", (), {"run_id": "r1"})()

        def get_run(self, run_id):
            data = type("D", (), {"tags": {"dataset_version": "v1"}, "params": {}})()
            return type("R", (), {"data": data})()

    assert registry_ops.get_dataset_version(C(), "m", "3") == "v1"


# ----------------------------------------------------------------------------- CT logging
class RecordingMlflow:
    def __init__(self):
        self.tags, self.metrics, self.dicts, self.artifacts = {}, {}, {}, []

    def set_tag(self, k, v): self.tags[k] = v
    def log_metric(self, k, v): self.metrics[k] = v
    def log_dict(self, d, name): self.dicts[name] = d
    def log_artifact(self, path, artifact_path=None): self.artifacts.append((path, artifact_path))


def test_ct_run_that_promotes_records_everything():
    m = RecordingMlflow()
    retrain = {"retrain": True, "trigger": "new_dataset_version", "reasons": ["champion was trained on 'v1'"]}
    promo = decide_promotion({"primary_score": 0.60}, {"primary_score": 0.70}, RULE).to_dict()
    log_ct_decisions(m, "v2", retrain, promo, champion_before=1, candidate_version=2,
                     champion_after=2, artifacts=["champion_metrics.json"])
    assert m.tags["run_type"] == "continuous_training" and m.tags["dataset_version"] == "v2"
    assert m.tags["retrain.decision"] == "train" and m.tags["retrain.trigger"] == "new_dataset_version"
    assert m.tags["promotion.decision"] == "promoted"
    assert (m.tags["registry.champion_before"], m.tags["registry.candidate_version"],
            m.tags["registry.champion_after"]) == ("1", "2", "2")
    assert m.artifacts == [("champion_metrics.json", "ct")]


def test_ct_run_that_retains_logs_the_reason():
    m = RecordingMlflow()
    promo = decide_promotion({"primary_score": 0.70}, {"primary_score": 0.40}, RULE).to_dict()
    log_ct_decisions(m, "v2", {"retrain": True, "trigger": "first_release", "reasons": ["x"]}, promo,
                     champion_before=1, candidate_version=2, champion_after=1)
    assert m.tags["promotion.decision"] == "retained"
    assert "below quality floor" in m.tags["promotion.reason"]
    assert m.tags["registry.champion_after"] == "1"


def test_ct_run_without_a_candidate_is_marked_not_evaluated():
    m = RecordingMlflow()
    log_ct_decisions(m, "v2", {"retrain": False, "trigger": "none", "reasons": ["healthy"]}, None, champion_before=3)
    assert m.tags["retrain.decision"] == "skip" and m.tags["promotion.decision"] == "not_evaluated"
    assert m.tags["registry.champion_after"] == "3"


def test_ct_run_records_the_github_run_url(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "me/repo")
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    m = RecordingMlflow()
    log_ct_decisions(m, "v2")
    assert m.tags["github_run_url"].endswith("/me/repo/actions/runs/42")


# ----------------------------------------------------------------------------- v1 labels, common groups
def v1_frames(root, **kw):
    return load_frames(root / "data" / "processed" / "complaints_v1.csv", root / "data" / "splits",
                       group_map_path=root / "artifacts" / "issue_group_map.json", **kw)


def test_v1_dataset_is_raw_labels_scored_in_the_same_groups_as_v2(trainable):
    v1 = trainable / "data" / "processed" / "complaints_v1.csv"
    v2 = trainable / "data" / "processed" / "complaints_v2.csv"
    assert detect_issue_labels(v1) == "raw" and detect_issue_labels(v2) == "group"
    f1 = v1_frames(trainable)
    f2 = load_frames(v2, trainable / "data" / "splits")
    assert "Closing your account" in set(f1["issue"]["train"]["label"])          # raw, not merged
    assert "Closing your account" not in set(f1["issue"]["train"]["group"])      # groups are merged
    for split in ("train", "validation"):                                          # identical truth either way
        pd.testing.assert_series_equal(f1["issue"][split]["group"], f2["issue"][split]["group"])


def test_raw_label_model_predicts_groups_with_the_same_contract(trainable, tmp_path):
    gm = load_group_map(trainable / "artifacts" / "issue_group_map.json")
    f = v1_frames(trainable)
    pr = train.fit_predictor(f, CFG, "raw", gm)
    out = pr.predict_frame(f["issue"]["validation"]["text"].head(30))
    assert list(out.columns) == ["product", "product_confidence", "issue_group", "issue_group_confidence", "issue_top3"]
    assert set(out["issue_group"]) <= set(gm["groups"]) and len(pr.group_classes) < len(pr.issue_classes)
    pr.save(tmp_path / "b")
    again = ComplaintIQPredictor.load(tmp_path / "b")
    pd.testing.assert_frame_equal(out, again.predict_frame(f["issue"]["validation"]["text"].head(30)))


def test_raw_mode_without_a_group_map_is_rejected(trainable):
    f = v1_frames(trainable)
    with pytest.raises(ValueError, match="group map"):
        train.fit_predictor(f, CFG, "raw", None)


def test_v1_champion_and_v2_candidate_are_scored_on_the_same_rows_and_classes(trainable):
    gm = load_group_map(trainable / "artifacts" / "issue_group_map.json")
    champ = train.fit_predictor(v1_frames(trainable), CFG, "raw", gm)
    cand = train.fit_predictor(load_frames(trainable / "data" / "processed" / "complaints_v2.csv",
                                           trainable / "data" / "splits"), CFG, "group", gm)
    held = v1_frames(trainable, splits=("holdout",))
    held2 = load_frames(trainable / "data" / "processed" / "complaints_v2.csv", trainable / "data" / "splits",
                        splits=("holdout",))
    m_champ = evaluate.compute_metrics(champ.predict_frame, held["product"]["holdout"], held["issue"]["holdout"])
    m_cand = evaluate.compute_metrics(cand.predict_frame, held2["product"]["holdout"], held2["issue"]["holdout"])
    assert m_champ["n_issue_rows"] == m_cand["n_issue_rows"] and m_champ["n_product_rows"] == m_cand["n_product_rows"]
    assert 0 <= m_champ["primary_score"] <= 1 and 0 <= m_cand["primary_score"] <= 1
    assert decide_promotion(m_champ, m_cand, PromotionRule("primary_score", 0.0, 0.0)).reasons


def test_evaluation_tables_have_scores_and_no_text(trainable):
    f = load_frames(trainable / "data" / "processed" / "complaints_v2.csv", trainable / "data" / "splits")
    pr = train.fit_predictor(f, CFG)
    metrics, tables = evaluate.evaluate_with_tables(pr.predict_frame, f["product"]["validation"], f["issue"]["validation"])
    for name, table in tables.items():
        assert list(table.columns) == ["class", "support", "precision", "recall", "f1"]
        assert not table["class"].astype(str).str.contains("noise").any()      # no narrative tokens leak in
    assert tables["per_class_issue_group"]["support"].sum() == metrics["n_issue_rows"]


def test_holdout_loading_does_not_need_the_training_split(trainable):
    f = load_frames(trainable / "data" / "processed" / "complaints_v2.csv", trainable / "data" / "splits",
                    splits=("holdout",))
    assert set(f["product"]) == {"holdout"} and set(f["issue"]) == {"holdout"}
