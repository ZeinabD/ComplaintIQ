
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, manager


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
