"""The ComplaintIQ combined model: Product classifier + Issue-group classifier + decoding.

Plain Python (no MLflow import) so it can be unit tested and used by the web app directly.
`src/models/pyfunc_model.py` wraps it for the MLflow registry.

Output of `predict_frame` (one row per complaint):
    product, product_confidence, issue_group, issue_group_confidence, issue_top3 (list)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.decoding import decode_hard, decode_soft

TEXT_COLUMNS = ("text", "Consumer complaint narrative")


def extract_texts(model_input) -> list:
    """Accept a DataFrame (column 'text' or the CFPB column), a Series, an array or a list."""
    if isinstance(model_input, pd.DataFrame):
        for col in TEXT_COLUMNS:
            if col in model_input.columns:
                return model_input[col].astype(str).tolist()
        return model_input.iloc[:, 0].astype(str).tolist()
    if isinstance(model_input, (pd.Series, np.ndarray, list, tuple)):
        return [str(t) for t in model_input]
    raise TypeError(f"Unsupported input type: {type(model_input).__name__}")


class ComplaintIQPredictor:
    def __init__(self, product_model, issue_model, valid_pairs: np.ndarray):
        self.product_model = product_model
        self.issue_model = issue_model
        self.product_classes = np.asarray(product_model.classes_)
        self.issue_classes = np.asarray(issue_model.classes_)
        self.V = np.asarray(valid_pairs, dtype=float)
        if self.V.shape != (len(self.issue_classes), len(self.product_classes)):
            raise ValueError(
                f"valid_pairs has shape {self.V.shape}, expected "
                f"({len(self.issue_classes)}, {len(self.product_classes)})"
            )

    def predict_frame(self, texts) -> pd.DataFrame:
        texts = [str(t) for t in texts]
        prod_p = self.product_model.predict_proba(texts)
        issue_p = self.issue_model.predict_proba(texts)
        hard = decode_hard(issue_p, prod_p, self.V)
        soft = decode_soft(issue_p, prod_p, self.V)
        top3 = np.argsort(-soft, axis=1)[:, :3]
        return pd.DataFrame(
            {
                "product": self.product_classes[prod_p.argmax(axis=1)],
                "product_confidence": prod_p.max(axis=1),
                "issue_group": self.issue_classes[hard.argmax(axis=1)],
                "issue_group_confidence": hard.max(axis=1),
                "issue_top3": [list(self.issue_classes[row]) for row in top3],
            }
        )

    # ------------------------------------------------------------------ persistence
    def save(self, directory) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.product_model, d / "product.joblib")
        joblib.dump(self.issue_model, d / "issue.joblib")
        meta = {
            "valid_pairs": self.V.tolist(),
            "product_classes": self.product_classes.tolist(),
            "issue_classes": self.issue_classes.tolist(),
        }
        (d / "decoding.json").write_text(json.dumps(meta), encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory) -> "ComplaintIQPredictor":
        d = Path(directory)
        meta = json.loads((d / "decoding.json").read_text(encoding="utf-8"))
        obj = cls(joblib.load(d / "product.joblib"), joblib.load(d / "issue.joblib"), np.array(meta["valid_pairs"]))
        if obj.product_classes.tolist() != meta["product_classes"] or obj.issue_classes.tolist() != meta["issue_classes"]:
            raise ValueError("Saved class order does not match the saved models.")
        return obj
