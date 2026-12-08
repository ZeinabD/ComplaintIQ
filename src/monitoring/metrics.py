"""Prometheus metrics for the API, served at /metrics."""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.monitoring.drift import DriftMonitor, load_profile

REQUESTS = Counter(
    "http_requests_total", "HTTP requests", ["method", "path", "status"]
)
LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
# The label "prediction" holds the predicted Product.
PREDICTIONS = Counter(
    "predictions_total", "Predictions made", ["prediction", "model_version"]
)
MODEL_INFO = Gauge("model_info", "Model version being served (always 1)", ["model_version"])
FEATURE_DRIFT = Gauge(
    "feature_drift", "PSI of the last predictions against the training data", ["feature"]
)

monitor = DriftMonitor()

_KNOWN_PATHS = {"/health", "/ready", "/model-info", "/predict", "/metrics", "/admin/reload"}


def metric_path(path: str) -> str:
    """Keep the number of label values small: the frontend files become 'other'."""
    if path in _KNOWN_PATHS:
        return path
    if path in ("/docs", "/redoc", "/openapi.json"):
        return "docs"
    return "other"


def observe_request(method: str, path: str, status: int, seconds: float) -> None:
    label = metric_path(path)
    REQUESTS.labels(method, label, str(status)).inc()
    LATENCY.labels(label).observe(seconds)


def register_model(model_version, dataset_version) -> bool:
    """Called after a model is loaded: publish its version, switch the drift
    reference to the profile of its dataset version, and forget old drift."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(str(model_version)).set(1)
    FEATURE_DRIFT.clear()
    profile = load_profile(dataset_version)
    monitor.set_reference(profile)
    return profile is not None


def observe_prediction(model_version, product: str, text_length: int, word_count: int):
    """Count one prediction; returns the new drift values when they were recalculated."""
    PREDICTIONS.labels(product, str(model_version)).inc()
    drift = monitor.record(text_length, word_count, product)
    if drift:
        for feature, value in drift.items():
            FEATURE_DRIFT.labels(feature).set(value)
    return drift


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
