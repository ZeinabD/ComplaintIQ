import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.analysis.issue_diagnostics import adjust_for_product
from src.data import prepare_v2
from src.models.decoding import build_valid_pairs, decode_hard, decode_soft
from src.models.predictor import ComplaintIQPredictor, extract_texts
from src.registry import evaluate, registry_ops
from src.registry.promotion import PromotionRule, decide_promotion
from src.tracking import reproducibility as repro
from src.training import train
from src.training.data import load_frames

pytest_plugins = ["test_prepare_v2"]
from test_prepare_v2 import N

CFG = train.load_training_config(ROOT / "configs" / "training.yaml")
CFG["tfidf"]["min_df"] = 2
CFG["decoding"]["min_pair_count"] = 5


@pytest.fixture
def trainable(project):
    """The prepare_v2 mini repo, plus Product split files, and v2 built."""
    root, df, _ = project
    prepare_v2.main(root=root, expected_rows=N)
    ids = np.random.default_rng(5).permutation(df["Complaint ID"].to_numpy())
    a, b = int(len(ids) * 0.7), int(len(ids) * 0.85)
    for split, arr in {"train": ids[:a], "validation": ids[a:b], "holdout": ids[b:]}.items():
        pd.DataFrame({"Complaint ID": arr}).to_csv(root / "data" / "splits" / f"product_{split}_ids.csv", index=False)
    return root


def frames_for(root, **kw):
    return load_frames(root / "data" / "processed" / "complaints_v2.csv", root / "data" / "splits", **kw)


# ----------------------------------------------------------------------------- decoding
def test_decoding_matches_the_diagnostics_implementation():
    rng = np.random.default_rng(0)
    n, g, p = 50, 6, 4
    proba = rng.dirichlet(np.ones(g), n)
    prod = rng.dirichlet(np.ones(p), n)
    V = (rng.random((g, p)) > 0.4).astype(float)
    V[V.sum(axis=1) == 0, :] = 1.0
    classes = [f"p{i}" for i in range(p)]
    assert np.allclose(decode_hard(proba, prod, V), adjust_for_product("hard_product", proba, V, prod, classes, None))
    assert np.allclose(decode_soft(proba, prod, V), adjust_for_product("soft_product", proba, V, prod, classes, None))


def test_valid_pairs_threshold_and_fallback():
    V = build_valid_pairs(
        products=["A"] * 6 + ["B"] * 2, groups=["g1"] * 6 + ["g2"] * 2,
        product_classes=["A", "B"], group_classes=["g1", "g2", "g3"], min_pair_count=5,
    )
    assert V[0].tolist() == [1, 0]          # g1 only valid for A
    assert V[1].tolist() == [1, 1]          # g2 seen too rarely anywhere -> not zeroed out
    assert V[2].tolist() == [1, 1]          # unseen group -> not zeroed out


def test_extract_texts_variants():
    assert extract_texts(pd.DataFrame({"text": ["a", "b"]})) == ["a", "b"]
    assert extract_texts(pd.DataFrame({"Consumer complaint narrative": ["x"]})) == ["x"]
    assert extract_texts(pd.DataFrame({"other": [1]})) == ["1"]
    assert extract_texts(["a", 2]) == ["a", "2"]
    with pytest.raises(TypeError):
        extract_texts(5)


# ----------------------------------------------------------------------------- data + model
def test_load_frames_uses_grouped_labels_and_never_the_holdout(trainable):
    f = frames_for(trainable)
    assert set(f["issue"]) == {"train", "validation"} and "holdout" not in f["product"]
    assert "Closing your account" not in set(f["issue"]["train"]["label"])   # merged into a group
    assert {"text", "label", "product"} <= set(f["issue"]["train"].columns)
    assert len(f["product"]["train"]) > len(f["issue"]["train"])             # ineligible rows excluded from Issue


def test_load_frames_rejects_a_dataset_without_groups(trainable):
    path = trainable / "data" / "processed" / "complaints_v2.csv"
    pd.read_csv(path).drop(columns=["Issue_group"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="dataset v2"):
        frames_for(trainable, issue_labels="group")
    with pytest.raises(ValueError, match="group map"):
        frames_for(trainable)   # auto -> raw labels, which need the frozen group map to score


def test_train_save_load_predict_roundtrip(trainable, tmp_path):
    f = frames_for(trainable)
    predictor = train.fit_predictor(f, CFG)
    out = predictor.predict_frame(f["issue"]["validation"]["text"].head(20))
    assert list(out.columns) == ["product", "product_confidence", "issue_group", "issue_group_confidence", "issue_top3"]
    assert len(out) == 20 and all(len(t) == 3 for t in out["issue_top3"])

    predictor.save(tmp_path / "bundle")
    again = ComplaintIQPredictor.load(tmp_path / "bundle")
    pd.testing.assert_frame_equal(out, again.predict_frame(f["issue"]["validation"]["text"].head(20)))


def test_top1_issue_is_always_valid_for_the_predicted_product(trainable):
    f = frames_for(trainable)
    pr = train.fit_predictor(f, CFG)
    out = pr.predict_frame(f["issue"]["validation"]["text"])
    p_idx = {c: i for i, c in enumerate(pr.product_classes)}
    g_idx = {c: i for i, c in enumerate(pr.issue_classes)}
    ok = [pr.V[g_idx[g], p_idx[p]] == 1.0 for g, p in zip(out["issue_group"], out["product"])]
    assert all(ok)


def test_metrics_names_and_primary_score(trainable):
    f = frames_for(trainable)
    pr = train.fit_predictor(f, CFG)
    m = evaluate.compute_metrics(pr.predict_frame, f["product"]["validation"], f["issue"]["validation"])
    for key in ("product_macro_f1", "issue_group_macro_f1", "issue_group_top3_accuracy", "primary_score"):
        assert 0.0 <= m[key] <= 1.0
    assert m["primary_score"] == pytest.approx((m["product_macro_f1"] + m["issue_group_macro_f1"]) / 2)
    assert m["issue_group_top3_accuracy"] >= m["issue_group_accuracy"]
    # and the promotion rule accepts these metrics as they are
    rule = PromotionRule("primary_score", quality_floor=0.0, min_improvement=0.005)
    assert decide_promotion(None, m, rule).promote


def test_evaluate_refuses_the_holdout_without_the_flag():
    with pytest.raises(SystemExit, match="holdout"):
        evaluate.main(["--model-uri", "models:/x@champion", "--split", "holdout"])


# ----------------------------------------------------------------------------- registry
class FakeNotFound(Exception):
    error_code = "RESOURCE_DOES_NOT_EXIST"


class FakeClient:
    def __init__(self, versions=("1", "2", "3")):
        self.aliases, self.tags, self.versions = {}, {}, set(versions)

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise FakeNotFound(f"alias {alias} not found")
        return type("MV", (), {"version": self.aliases[alias]})()

    def get_registered_model(self, name):
        return type("RM", (), {"aliases": dict(self.aliases)})()

    def get_model_version(self, name, version):
        if str(version) not in self.versions:
            raise FakeNotFound("version does not exist")

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop(alias, None)

    def set_model_version_tag(self, name, version, key, value):
        self.tags[(str(version), key)] = value


def test_first_promotion_has_no_previous():
    c = FakeClient()
    assert registry_ops.promote(c, "m", "1") is None
    assert c.aliases == {"champion": "1"}



def test_promote_remembers_previous_and_rollback_consumes_previous():
    c = FakeClient()
    registry_ops.promote(c, "m", "1")

    assert registry_ops.promote(c, "m", "2") == "1"
    assert c.aliases == {"champion": "2", "previous_champion": "1"}
    assert c.tags[("2", "promoted_over")] == "1"

    assert registry_ops.rollback(c, "m") == ("1", "2")

    # Previous champion is restored, and the rollback alias is consumed.
    assert c.aliases == {"champion": "1"}

    # A second rollback must not restore version 2.
    with pytest.raises(RuntimeError, match="No previous champion exists"):
        registry_ops.rollback(c, "m")



def test_promote_unknown_version_changes_nothing():
    c = FakeClient()
    registry_ops.promote(c, "m", "1")
    with pytest.raises(FakeNotFound):
        registry_ops.promote(c, "m", "99")
    assert c.aliases == {"champion": "1"}


def test_rollback_without_previous_fails_and_other_errors_are_not_swallowed():
    c = FakeClient()
    registry_ops.promote(c, "m", "1")
    with pytest.raises(RuntimeError, match="No previous champion exists"):
        registry_ops.rollback(c, "m")

    class Broken(FakeClient):
        def get_model_version_by_alias(self, name, alias):
            raise PermissionError("401 unauthorized")

    with pytest.raises(PermissionError):
        registry_ops.get_alias_version(Broken(), "m", "champion")


def test_candidate_alias_is_not_used_as_rollback_fallback():
    c = FakeClient(versions=("3", "4"))
    c.aliases = {
        "champion": "3",
        "candidate": "4",
    }

    with pytest.raises(RuntimeError, match="No previous champion exists"):
        registry_ops.rollback(c, "m")

    # Neither alias changes. The rejected candidate remains only a candidate.
    assert c.aliases == {
        "champion": "3",
        "candidate": "4",
    }


def test_rollback_cleans_stale_alias_when_it_matches_champion():
    c = FakeClient()
    c.aliases = {
        "champion": "3",
        "previous_champion": "3",
    }

    assert registry_ops.rollback(c, "m") == ("3", "3")
    assert c.aliases == {"champion": "3"}


# ----------------------------------------------------------------------------- reproducibility at a tag
def test_dvc_hashes_and_sha_at_a_git_tag(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    lock = "schema: '2.0'\nstages:\n  prepare:\n    outs:\n    - path: data/processed/complaints_v1.csv\n      md5: abc123\n"
    (tmp_path / "dvc.lock").write_text(lock)
    git("add", "dvc.lock")
    git("commit", "-q", "-m", "v1")
    git("tag", "dataset-v1")
    (tmp_path / "dvc.lock").write_text(lock.replace("abc123", "zzz999"))
    git("commit", "-qam", "later")
    assert repro.read_dvc_hashes_at_ref("dataset-v1", tmp_path) == {"data/processed/complaints_v1.csv": "abc123"}
    assert repro.read_dvc_hashes(tmp_path) == {"data/processed/complaints_v1.csv": "zzz999"}
    assert repro.git_sha_at_ref("dataset-v1", tmp_path) != repro.git_sha(tmp_path)
    assert repro.read_dvc_hashes_at_ref("no-such-tag", tmp_path) == {}


def test_read_dvc_hashes_ignores_the_dvc_config_folder_and_venv(tmp_path):
    (tmp_path / ".dvc").mkdir()                       # a DIRECTORY whose name matches *.dvc
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "x.dvc").write_text("outs:\n- path: x\n  md5: bad\n")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "file.csv.dvc").write_text("outs:\n- md5: good1\n  path: file.csv\n")
    assert repro.read_dvc_hashes(tmp_path) == {"data/raw/file.csv": "good1"}


class DagsHubStyleClient(FakeClient):
    """Missing alias -> INVALID_PARAMETER_VALUE with no message (what DagsHub returns)."""

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            exc = Exception("INVALID_PARAMETER_VALUE: Response: {}")
            exc.error_code = "INVALID_PARAMETER_VALUE"
            raise exc
        return super().get_model_version_by_alias(name, alias)


def test_dagshub_style_missing_alias_means_none_and_first_promotion_works():
    c = DagsHubStyleClient()
    assert registry_ops.get_alias_version(c, "m", "champion") is None
    assert registry_ops.promote(c, "m", "1") is None
    assert registry_ops.get_alias_version(c, "m", "champion") == "1"
    assert registry_ops.promote(c, "m", "2") == "1"


def test_invalid_parameter_with_the_alias_present_is_not_hidden_as_none():
    class Odd(FakeClient):
        def get_model_version_by_alias(self, name, alias):
            exc = Exception("boom")
            exc.error_code = "INVALID_PARAMETER_VALUE"
            raise exc

    c = Odd()
    c.aliases["champion"] = "4"
    assert registry_ops.get_alias_version(c, "m", "champion") == "4"


def test_config_resolution_prefers_explicit_then_version_specific_then_default(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "training.yaml").write_text("seed: 1\n")
    assert train.resolve_config("v1", root=tmp_path) == tmp_path / "configs" / "training.yaml"
    (tmp_path / "configs" / "training_v2.yaml").write_text("seed: 2\n")
    assert train.resolve_config("v2", root=tmp_path) == tmp_path / "configs" / "training_v2.yaml"
    assert train.resolve_config("v1", root=tmp_path) == tmp_path / "configs" / "training.yaml"
    assert train.resolve_config("v2", explicit="x.yaml", root=tmp_path) == Path("x.yaml")
