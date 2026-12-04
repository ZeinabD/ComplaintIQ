
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import ModelManager, app, manager, mount_frontend


class FakeModel:
    """A lightweight model used only for API testing."""

    def predict(self, model_input):
        return pd.DataFrame([{
            "product": "Credit card or prepaid card",
            "product_confidence": 0.95,
            "issue_group": "Fees or interest",
            "issue_group_confidence": 0.82,
            "issue_top3": [
                "Fees or interest",
                "Problem with a purchase shown on your statement",
                "Other features, terms, or problems",
            ],
        }])


def setup_fake_model():
    """Prepare the app with a fake model instead of contacting DagsHub."""
    manager.model = FakeModel()
    manager.version = "test-version"
    manager.dataset_version = "test-dataset"
    manager.ready = True



def test_successful_prediction(monkeypatch):
    # Prevent FastAPI startup from downloading the real model.
    monkeypatch.setattr(
        manager,
        "load_champion_model",
        lambda: None,
    )

    setup_fake_model()

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "text": "I was charged an unexpected fee on my credit card."
            },
        )

    assert response.status_code == 200

    result = response.json()

    assert result["product"] == "Credit card or prepaid card"
    assert result["product_confidence"] == 0.95
    assert result["issue_group"] == "Fees or interest"
    assert result["issue_group_confidence"] == 0.82
    assert len(result["issue_top3"]) == 3


def test_empty_complaint_rejected(monkeypatch):
    monkeypatch.setattr(
        manager,
        "load_champion_model",
        lambda: None,
    )

    setup_fake_model()

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": ""},
        )

    assert response.status_code == 422


def test_app_not_ready_returns_503(monkeypatch):
    monkeypatch.setattr(
        manager,
        "load_champion_model",
        lambda: None,
    )

    manager.model = None
    manager.version = None
    manager.dataset_version = None
    manager.ready = False

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not ready."


def test_model_info_returns_loaded_version(monkeypatch):
    monkeypatch.setattr(
        manager,
        "load_champion_model",
        lambda: None,
    )

    setup_fake_model()

    with TestClient(app) as client:
        response = client.get("/model-info")

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == "complaintiq-model"
    assert result["model_version"] == "test-version"
    assert result["alias"] == "champion"
    assert result["dataset_version"] == "test-dataset"
    assert result["status"] == "ready"


def test_whitespace_complaint_rejected(monkeypatch):
    monkeypatch.setattr(
        manager,
        "load_champion_model",
        lambda: None,
    )

    setup_fake_model()

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": "     "},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Complaint text cannot be empty or whitespace."
    )



def test_reload_is_disabled_without_admin_token(monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    setup_fake_model()

    client = TestClient(app)
    response = client.post("/admin/reload", headers={"X-Admin-Token": "anything"})

    assert response.status_code == 404


def test_reload_rejects_wrong_or_missing_token(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")
    calls = []
    monkeypatch.setattr(manager, "load_champion_model", lambda: calls.append("load"))
    setup_fake_model()

    client = TestClient(app)
    wrong = client.post("/admin/reload", headers={"X-Admin-Token": "wrong"})
    missing = client.post("/admin/reload")

    assert wrong.status_code == 401
    assert missing.status_code == 401
    assert calls == []


def test_reload_with_valid_token_switches_version(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")

    def fake_load():
        manager.version = "4"
        manager.dataset_version = "v2"
        manager.ready = True

    monkeypatch.setattr(manager, "load_champion_model", fake_load)
    setup_fake_model()

    client = TestClient(app)
    response = client.post("/admin/reload", headers={"X-Admin-Token": "test-token"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "reloaded"
    assert body["previous_version"] == "test-version"
    assert body["model_version"] == "4"
    assert client.get("/model-info").json()["model_version"] == "4"


def test_failed_reload_keeps_previous_model(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")

    def failing_load():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(manager, "load_champion_model", failing_load)
    setup_fake_model()

    client = TestClient(app)
    response = client.post("/admin/reload", headers={"X-Admin-Token": "test-token"})

    assert response.status_code == 503
    assert manager.version == "test-version"
    assert client.get("/ready").status_code == 200
    assert client.get("/model-info").json()["model_version"] == "test-version"


def test_loader_uses_champion_even_when_newer_candidate_exists(monkeypatch):
    aliases = {"champion": "3", "candidate": "4"}
    loaded_uris = []

    def fake_load_model(uri):
        loaded_uris.append(uri)
        return FakeModel()

    monkeypatch.setattr(main_module, "configure_mlflow", lambda: None)
    monkeypatch.setattr(main_module, "MlflowClient", lambda: object())
    monkeypatch.setattr(
        main_module, "get_alias_version", lambda client, name, alias: aliases.get(alias)
    )
    monkeypatch.setattr(
        main_module, "get_dataset_version", lambda client, name, version: "v1"
    )
    class FakeMlflow:
        class pyfunc:
            load_model = staticmethod(fake_load_model)

    # Replace the mlflow name inside app.main and make sure nothing can reach DagsHub.
    monkeypatch.setattr(main_module, "mlflow", FakeMlflow)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    fresh_manager = ModelManager()
    fresh_manager.load_champion_model()

    assert loaded_uris == [f"models:/{main_module.MODEL_NAME}/3"]
    assert fresh_manager.version == "3"
    assert fresh_manager.dataset_version == "v1"
    assert fresh_manager.ready is True




def test_reload_while_another_reload_is_running_returns_409(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")
    calls = []
    monkeypatch.setattr(manager, "load_champion_model", lambda: calls.append("load"))
    setup_fake_model()

    client = TestClient(app)
    assert manager.lock.acquire(blocking=False)  # simulate a reload in progress
    try:
        response = client.post("/admin/reload", headers={"X-Admin-Token": "test-token"})
    finally:
        manager.lock.release()

    assert response.status_code == 409
    assert calls == []
    assert manager.version == "test-version"


def test_lock_is_released_after_a_failed_reload(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-token")

    def failing_load():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(manager, "load_champion_model", failing_load)
    setup_fake_model()

    client = TestClient(app)
    response = client.post("/admin/reload", headers={"X-Admin-Token": "test-token"})

    assert response.status_code == 503
    assert not manager.lock.locked()


def test_too_long_complaint_rejected(monkeypatch):
    monkeypatch.setattr(manager, "load_champion_model", lambda: None)
    setup_fake_model()

    with TestClient(app) as client:
        response = client.post("/predict", json={"text": "x" * 10001})

    assert response.status_code == 422


def test_missing_or_wrong_typed_text_field_rejected(monkeypatch):
    monkeypatch.setattr(manager, "load_champion_model", lambda: None)
    setup_fake_model()

    with TestClient(app) as client:
        for payload in ({}, {"wrong": "field"}, {"text": None}, {"text": ["a", "b"]}):
            response = client.post("/predict", json=payload)
            assert response.status_code == 422, payload


def test_frontend_is_served_without_shadowing_the_api(tmp_path):
    (tmp_path / "index.html").write_text("<html><body>ComplaintIQ</body></html>", encoding="utf-8")
    test_app = FastAPI()

    @test_app.get("/health")
    def health():
        return {"status": "alive"}

    assert mount_frontend(test_app, tmp_path) is True

    client = TestClient(test_app)
    assert client.get("/health").json() == {"status": "alive"}
    assert "ComplaintIQ" in client.get("/").text


def test_frontend_mount_is_skipped_when_the_folder_is_missing(tmp_path):
    assert mount_frontend(FastAPI(), tmp_path / "missing") is False
