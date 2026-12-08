"""Logging, request IDs and metrics of the API (uses a fake model, no DagsHub)."""

import json

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, manager
from src.monitoring import drift, metrics

SECRET_TEXT = "My very private complaint about account 123456789"


class FakeModel:
    def predict(self, model_input):
        return pd.DataFrame([{
            "product": "Credit card or prepaid card",
            "product_confidence": 0.95,
            "issue_group": "Fees or interest",
            "issue_group_confidence": 0.82,
            "issue_top3": ["Fees or interest", "Other", "Managing an account"],
        }])


def setup_fake_model():
    manager.model = FakeModel()
    manager.version = "test-version"
    manager.dataset_version = "test-dataset"
    manager.ready = True


def json_lines(text):
    lines = []
    for line in text.splitlines():
        try:
            lines.append(json.loads(line))
        except ValueError:
            pass  # Uvicorn or MLflow lines are not JSON
    return lines


def test_request_id_is_echoed_and_generated():
    setup_fake_model()
    client = TestClient(app)

    echoed = client.get("/health", headers={"X-Request-ID": "abc123"})
    generated = client.get("/health")

    assert echoed.headers["X-Request-ID"] == "abc123"
    assert len(generated.headers["X-Request-ID"]) >= 8


def test_prediction_logs_json_with_request_id_and_never_the_text(capsys):
    setup_fake_model()
    client = TestClient(app)

    response = client.post(
        "/predict", json={"text": SECRET_TEXT}, headers={"X-Request-ID": "req-1"}
    )
    out = capsys.readouterr().out

    assert response.status_code == 200
    assert SECRET_TEXT not in out
    assert "123456789" not in out
    mine = [line for line in json_lines(out) if line.get("request_id") == "req-1"]
    events = {line["event"] for line in mine}
    assert {"request", "prediction_made"} <= events
    made = next(line for line in mine if line["event"] == "prediction_made")
    assert made["model_version"] == "test-version"
    assert made["product"] == "Credit card or prepaid card"
    assert made["text_length"] == len(SECRET_TEXT)
    assert made["word_count"] == len(SECRET_TEXT.split())
    assert "latency_ms" in made
    request_line = next(line for line in mine if line["event"] == "request")
    assert request_line["method"] == "POST"
    assert request_line["path"] == "/predict"
    assert request_line["status"] == 200
    assert "duration_ms" in request_line


def test_a_failed_request_is_logged_at_error_level(capsys):
    manager.model = None
    manager.version = None
    manager.ready = False
    client = TestClient(app)

    response = client.post(
        "/predict", json={"text": "hello"}, headers={"X-Request-ID": "req-fail"}
    )
    out = capsys.readouterr().out

    assert response.status_code == 503
    line = next(
        item for item in json_lines(out)
        if item.get("request_id") == "req-fail" and item["event"] == "request"
    )
    assert line["level"] == "error"
    assert line["status"] == 503


def test_metrics_endpoint_lists_all_five_metrics():
    setup_fake_model()
    client = TestClient(app)
    client.post("/predict", json={"text": "A short complaint about a fee."})

    body = client.get("/metrics").text

    for name in (
        "http_requests_total",
        "http_request_duration_seconds",
        "predictions_total",
        "model_info",
        "feature_drift",
    ):
        assert name in body
    assert 'path="/predict"' in body
    assert 'model_version="test-version"' in body
    assert 'prediction="Credit card or prepaid card"' in body


def test_register_model_without_a_profile_does_not_fail():
    assert metrics.register_model("9", "no-such-dataset") is False
    assert 'model_version="9"' in client_metrics()


def client_metrics():
    return metrics.render_metrics()[0].decode()


def test_drift_values_are_published_after_100_predictions():
    texts = ["word " * n for n in range(20, 220)]
    profile = drift.build_profile(texts, ["Mortgage"] * len(texts), "v-test")
    metrics.monitor.set_reference(profile)
    try:
        for _ in range(100):
            metrics.observe_prediction("1", "Mortgage", 100, 20)
        body = client_metrics()
    finally:
        metrics.monitor.set_reference(None)

    for feature in ("text_length", "word_count", "product_share"):
        assert f'feature_drift{{feature="{feature}"}}' in body
