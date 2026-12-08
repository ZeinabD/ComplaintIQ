
import os
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
import structlog
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from src.monitoring.drift import DRIFT_THRESHOLD
from src.monitoring.logs import configure_logging
from src.monitoring.metrics import (
    observe_prediction,
    observe_request,
    register_model,
    render_metrics,
)
from src.registry.registry_ops import (
    CHAMPION,
    DEFAULT_NAME,
    get_alias_version,
    get_dataset_version,
)
from src.tracking.mlflow_config import configure_mlflow

# --------------------------------------------------
# Configuration
# --------------------------------------------------

# One JSON object per line on standard output; the level comes from LOG_LEVEL.
configure_logging()
log = structlog.get_logger()

MODEL_NAME = DEFAULT_NAME


# --------------------------------------------------
# Model manager
# --------------------------------------------------

class ModelManager:

    def __init__(self):
        self.model = None
        self.version = None
        self.dataset_version = None
        self.ready = False
        # Only one load or reload at a time (a load takes about 30 seconds).
        self.lock = threading.Lock()

    def load_champion_model(self):
        """Load the exact model version currently assigned to champion.

        The active model is replaced only after the new one has loaded and
        passed a test prediction. If anything fails, the previous model (if
        any) keeps serving and the exception is raised to the caller.
        """

        configure_mlflow()
        client = MlflowClient()

        version = get_alias_version(client, MODEL_NAME, CHAMPION)

        if version is None:
            raise RuntimeError("No champion model is registered.")

        log.info("model_loading", model_version=str(version))

        model_uri = f"models:/{MODEL_NAME}/{version}"
        candidate_model = mlflow.pyfunc.load_model(model_uri)

        # Verify that the model can actually make a prediction.
        test_input = pd.DataFrame({
            "text": ["This is a synthetic model readiness check."]
        })

        test_output = candidate_model.predict(test_input)

        expected_columns = {
            "product",
            "product_confidence",
            "issue_group",
            "issue_group_confidence",
            "issue_top3",
        }

        if not expected_columns.issubset(set(test_output.columns)):
            raise RuntimeError("Model output does not match the expected prediction format.")

        dataset_version = get_dataset_version(
            client, MODEL_NAME, version
        )

        # Only replace the active model after all checks succeed.
        self.model = candidate_model
        self.version = version
        self.dataset_version = dataset_version
        self.ready = True

        # Monitoring must never break model loading.
        try:
            has_profile = register_model(version, dataset_version)
        except Exception:
            has_profile = False
            log.exception("monitoring_registration_failed")

        log.info(
            "model_loaded",
            model_version=str(version),
            dataset_version=str(dataset_version),
            drift_profile_found=has_profile,
        )


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


# --------------------------------------------------
# Application startup
# --------------------------------------------------

manager = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        manager.load_champion_model()
    except Exception:
        log.exception("champion_load_failed", detail="App is not ready.")

    yield


app = FastAPI(
    title="ComplaintIQ API",
    description="Predict financial complaint products and issue groups.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Request logging and metrics
# --------------------------------------------------

# Probes and scrapes are logged only at DEBUG, so they do not drown real traffic.
_QUIET_PATHS = {"/health", "/ready", "/metrics"}


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Give every request an ID, then log it and count it when it ends."""
    request_id = (request.headers.get("X-Request-ID") or "").strip()[:64]
    if not request_id:
        request_id = uuid.uuid4().hex[:12]

    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)

    started = time.perf_counter()
    status = 500
    response = None
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        seconds = time.perf_counter() - started
        path = request.url.path
        fields = {
            "method": request.method,
            "path": path,
            "status": status,
            "duration_ms": round(seconds * 1000, 2),
        }
        if status >= 500:
            log.error("request", **fields)
        elif status >= 400:
            log.warning("request", **fields)
        elif path in _QUIET_PATHS:
            log.debug("request", **fields)
        else:
            log.info("request", **fields)
        try:
            observe_request(request.method, path, status, seconds)
        except Exception:
            log.exception("metrics_failed")
        structlog.contextvars.clear_contextvars()


# --------------------------------------------------
# Endpoints
# --------------------------------------------------

@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/ready")
def readiness():
    if not manager.ready:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready.",
        )

    return {"status": "ready"}


@app.get("/metrics")
def metrics():
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


@app.get("/model-info")
def model_info():
    if not manager.ready:
        raise HTTPException(
            status_code=503,
            detail="No champion model is currently loaded.",
        )

    return {
        "model_name": MODEL_NAME,
        "model_version": manager.version,
        "alias": CHAMPION,
        "dataset_version": manager.dataset_version,
        "status": "ready",
    }


@app.post("/admin/reload")
def reload_model(x_admin_token: str | None = Header(default=None)):
    """Re-resolve the champion alias and reload the model without restarting.

    Disabled (404) unless the ADMIN_TOKEN environment variable is set.
    Returns 409 if another reload is already running.
    """
    admin_token = os.environ.get("ADMIN_TOKEN")
    if not admin_token:
        raise HTTPException(status_code=404, detail="Not found.")

    if x_admin_token is None or not secrets.compare_digest(
        x_admin_token.encode("utf-8"), admin_token.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid admin token.")

    previous_version = manager.version

    # Do not queue a second full model load behind the first one.
    if not manager.lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Reload already in progress.")
    try:
        manager.load_champion_model()
    except Exception:
        log.exception("model_reload_failed")
        raise HTTPException(
            status_code=503,
            detail="Reload failed; the previously loaded model is unchanged.",
        )
    finally:
        manager.lock.release()

    return {
        "status": "reloaded",
        "previous_version": previous_version,
        "model_version": manager.version,
        "dataset_version": manager.dataset_version,
    }


def record_prediction(prediction: dict, complaint: str, latency_ms: float) -> None:
    """Log and count one prediction. Never logs the complaint text itself,
    and never raises: monitoring must not turn a good prediction into an error."""
    try:
        text_length = len(complaint)
        word_count = len(complaint.split())
        model_version = str(manager.version)
        product = str(prediction["product"])

        log.info(
            "prediction_made",
            model_version=model_version,
            product=product,
            product_confidence=round(prediction["product_confidence"], 4),
            issue_group=str(prediction["issue_group"]),
            issue_group_confidence=round(prediction["issue_group_confidence"], 4),
            latency_ms=latency_ms,
            text_length=text_length,
            word_count=word_count,
        )

        drift = observe_prediction(model_version, product, text_length, word_count)
        if drift:
            drifting = [name for name, value in drift.items() if value >= DRIFT_THRESHOLD]
            event = log.warning if drifting else log.info
            event(
                "drift_checked",
                model_version=model_version,
                threshold=DRIFT_THRESHOLD,
                drifting_features=drifting,
                **{name: round(value, 4) for name, value in drift.items()},
            )
    except Exception:
        log.exception("monitoring_failed")


@app.post("/predict")
def predict(payload: PredictionRequest):

    if not manager.ready or manager.model is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )

    complaint = payload.text.strip()

    if not complaint:
        raise HTTPException(
            status_code=422,
            detail="Complaint text cannot be empty or whitespace.",
        )

    model_input = pd.DataFrame({"text": [complaint]})

    started = time.perf_counter()
    try:
        result = manager.model.predict(model_input)
        prediction = result.iloc[0].to_dict()

        # Convert NumPy scalar values into JSON-compatible Python values.
        prediction["product_confidence"] = float(
            prediction["product_confidence"]
        )
        prediction["issue_group_confidence"] = float(
            prediction["issue_group_confidence"]
        )
        prediction["issue_top3"] = [
            str(item) for item in prediction["issue_top3"]
        ]

    except Exception:
        log.exception("prediction_failed")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the complaint.",
        )

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    record_prediction(prediction, complaint, latency_ms)

    return prediction


# --------------------------------------------------
# Frontend (the built React app; the Dockerfile copies it to /app/static)
# --------------------------------------------------

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def mount_frontend(application: FastAPI, directory: Path) -> bool:
    """Serve the built frontend from `directory`; return False if it does not exist."""
    if not directory.is_dir():
        return False
    application.mount("/", StaticFiles(directory=directory, html=True), name="frontend")
    return True


# Mounted last, so every API route defined above takes priority.
mount_frontend(app, STATIC_DIR)
