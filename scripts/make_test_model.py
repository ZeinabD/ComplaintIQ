"""Build a tiny synthetic ComplaintIQ model and register it in a LOCAL MLflow store.

Used by the container smoke test (CI and staging): it needs no DagsHub account and no secrets.
The model is registered twice: version 1 gets the alias "champion" and version 2 the alias
"candidate", so the app must serve the approved champion even though a newer candidate exists.
No real complaint text is used.
"""

import os
import tempfile
from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import sklearn
from mlflow import MlflowClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.decoding import build_valid_pairs
from src.models.predictor import ComplaintIQPredictor
from src.models.pyfunc_model import ComplaintIQModel
from src.registry.registry_ops import DEFAULT_NAME

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_DIR = Path(os.environ.get("TEST_MLFLOW_DIR", "/tmp/mlflow"))

# (product, issue group) pairs that occur together
PAIRS = [
    ("Bank account", "Fees or interest"),
    ("Bank account", "Closing an account"),
    ("Credit card", "Fees or interest"),
    ("Credit card", "Fraud or scam"),
    ("Loan", "Fraud or scam"),
    ("Loan", "Managing the loan"),
]
PRODUCT_WORDS = {"Bank account": "account", "Credit card": "card", "Loan": "loan"}
ISSUE_WORDS = {
    "Fees or interest": "fee",
    "Closing an account": "close",
    "Fraud or scam": "fraud",
    "Managing the loan": "manage",
}


def make_data(n_per_pair=60, seed=0):
    rng = np.random.default_rng(seed)
    texts, products, issues = [], [], []
    for product, issue in PAIRS:
        for _ in range(n_per_pair):
            tokens = [PRODUCT_WORDS[product]] * 3 + [ISSUE_WORDS[issue]] * 4
            tokens += [f"word{rng.integers(0, 40)}" for _ in range(6)]
            rng.shuffle(tokens)
            texts.append(" ".join(tokens))
            products.append(product)
            issues.append(issue)
    return texts, products, issues


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, dtype=np.float32)),
        ("classifier", LogisticRegression(max_iter=200, random_state=0)),
    ])


def main():
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(STORE_DIR / 'mlflow.db').as_posix()}"
    if tracking_uri.lower().startswith(("http://", "https://")):
        raise SystemExit("Refusing to create a test model on a remote MLflow server.")

    texts, products, issues = make_data()
    product_model = build_pipeline().fit(texts, products)
    issue_model = build_pipeline().fit(texts, issues)
    valid_pairs = build_valid_pairs(
        products, issues, product_model.classes_, list(issue_model.classes_), 5
    )
    predictor = ComplaintIQPredictor(product_model, issue_model, valid_pairs)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name("smoke-test")
    if experiment is None:
        experiment_id = client.create_experiment(
            "smoke-test", artifact_location=(STORE_DIR / "artifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id

    with mlflow.start_run(experiment_id=experiment_id, run_name="smoke-test-model"):
        mlflow.set_tag("dataset_version", "smoke-test")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = predictor.save(Path(tmp) / "bundle")
            info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=ComplaintIQModel(),
                artifacts={"bundle": str(bundle)},
                code_paths=[str(PROJECT_ROOT / "src")],
                pip_requirements=[
                    f"scikit-learn=={sklearn.__version__}",
                    f"numpy=={np.__version__}",
                    "pandas",
                    "joblib",
                ],
            )

    champion = mlflow.register_model(info.model_uri, DEFAULT_NAME)
    candidate = mlflow.register_model(info.model_uri, DEFAULT_NAME)
    client.set_registered_model_alias(DEFAULT_NAME, "champion", str(champion.version))
    client.set_registered_model_alias(DEFAULT_NAME, "candidate", str(candidate.version))
    print(
        f"Test model ready: {DEFAULT_NAME} champion=version {champion.version}, "
        f"candidate=version {candidate.version} (store: {tracking_uri})"
    )


if __name__ == "__main__":
    main()