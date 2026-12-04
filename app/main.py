
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from mlflow import MlflowClient
from pydantic import BaseModel, Field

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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

        logger.info("Loading champion model version %s", version)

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

        logger.info("Champion model version %s is ready.", version)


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
        logger.exception("Champion model could not be loaded. App is not ready.")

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
        logger.exception("Model reload failed.")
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

        return prediction

    except Exception:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the complaint.",
        )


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
