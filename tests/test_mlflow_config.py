import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tracking import mlflow_config as cfg  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_mlflow(monkeypatch):
    calls = {}
    mod = types.ModuleType("mlflow")
    mod.set_tracking_uri = lambda uri: calls.__setitem__("uri", uri)
    monkeypatch.setitem(sys.modules, "mlflow", mod)
    return calls


def test_falls_back_to_local_sqlite_database():
    assert cfg.get_tracking_uri() == cfg.LOCAL_TRACKING_URI
    assert cfg.LOCAL_TRACKING_URI.startswith("sqlite:///") and not cfg.is_remote()


def test_environment_variable_wins(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    assert cfg.get_tracking_uri() == "https://dagshub.com/u/r.mlflow" and cfg.is_remote()


def test_empty_variable_counts_as_unset(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    assert cfg.get_tracking_uri() == cfg.LOCAL_TRACKING_URI


def test_remote_server_without_credentials_fails_clearly(monkeypatch, fake_mlflow):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_PASSWORD"):
        cfg.configure_mlflow()
    assert "uri" not in fake_mlflow  # nothing was configured


def test_remote_with_credentials_sets_uri_and_never_returns_secrets(monkeypatch, fake_mlflow):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/u/r.mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "u")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "super-secret-token")
    uri = cfg.configure_mlflow()
    assert uri == fake_mlflow["uri"] == "https://dagshub.com/u/r.mlflow"
    assert "super-secret-token" not in uri


def test_local_configuration_creates_the_artifact_folder(monkeypatch, tmp_path, fake_mlflow):
    monkeypatch.setattr(cfg, "ARTIFACT_DIR", tmp_path / "mlartifacts")
    uri = cfg.configure_mlflow()
    assert uri == cfg.LOCAL_TRACKING_URI and (tmp_path / "mlartifacts").is_dir()
