"""Drift of live traffic compared with the champion's training data.

Pure Python (numpy and pandas only): no web or Prometheus code lives here.

Drift is measured with the Population Stability Index (PSI) for three things:
the length of the complaint, its number of words, and the mix of predicted
Products. 0 means "same as training"; 0.20 or more is the usual line for a
significant shift (DRIFT_THRESHOLD).
"""

from __future__ import annotations

import json
import re
import threading
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

DRIFT_THRESHOLD = 0.20
WINDOW_SIZE = 500    # drift is computed over the last 500 predictions
RECALC_EVERY = 100   # and recalculated every 100 predictions
OTHER = "__other__"  # a predicted Product that was not in the training data
PROFILE_DIR = Path(__file__).resolve().parent / "profiles"

TEXT_LENGTH = "text_length"
WORD_COUNT = "word_count"
PRODUCT_SHARE = "product_share"


def psi(reference, current, eps: float = 1e-4) -> float:
    """Population Stability Index between two lists of proportions."""
    ref = np.clip(np.asarray(reference, dtype=float), eps, None)
    cur = np.clip(np.asarray(current, dtype=float), eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _numeric_proportions(values, edges) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    bins = np.searchsorted(np.asarray(edges, dtype=float), values, side="right")
    counts = np.bincount(bins, minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def _categorical_proportions(values, categories) -> np.ndarray:
    counts = {c: 0 for c in categories}
    counts[OTHER] = 0
    for value in values:
        counts[value if value in counts else OTHER] += 1
    total = max(len(values), 1)
    return np.array([counts[c] for c in [*categories, OTHER]], dtype=float) / total


def build_profile(texts, products, dataset_version: str, bins: int = 10) -> dict:
    """Describe the training data: edges and shares for each monitored feature."""
    cleaned = [str(t).strip() for t in texts]
    lengths = np.array([len(t) for t in cleaned], dtype=float)
    words = np.array([len(t.split()) for t in cleaned], dtype=float)

    features = {}
    for name, values in ((TEXT_LENGTH, lengths), (WORD_COUNT, words)):
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
        features[name] = {
            "type": "numeric",
            "edges": [float(e) for e in edges],
            "proportions": [round(float(p), 6) for p in _numeric_proportions(values, edges)],
        }

    shares = pd.Series(list(products)).value_counts(normalize=True).sort_index()
    categories = [str(c) for c in shares.index]
    features[PRODUCT_SHARE] = {
        "type": "categorical",
        "categories": categories,
        "proportions": [round(float(p), 6) for p in shares.to_numpy()] + [0.0],
    }
    return {"dataset_version": dataset_version, "n_rows": len(cleaned), "features": features}


def load_profile(dataset_version, directory: Path | None = None) -> dict | None:
    """Read drift_profile_<dataset_version>.json, or None if it is not usable."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(dataset_version or "")):
        return None
    path = (directory or PROFILE_DIR) / f"drift_profile_{dataset_version}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class DriftMonitor:
    """Keeps the last predictions and computes drift against a profile."""

    def __init__(self, window: int = WINDOW_SIZE, every: int = RECALC_EVERY):
        self._every = every
        self._window: deque = deque(maxlen=window)
        self._profile: dict | None = None
        self._count = 0
        self._lock = threading.Lock()

    def set_reference(self, profile: dict | None) -> None:
        """Use a new profile (or none) and start counting again."""
        with self._lock:
            self._profile = profile
            self._window.clear()
            self._count = 0

    def record(self, text_length: int, word_count: int, product: str) -> dict | None:
        """Add one prediction; return {feature: drift} when it is time to recalculate."""
        with self._lock:
            if self._profile is None:
                return None
            self._window.append((text_length, word_count, product))
            self._count += 1
            if self._count % self._every != 0:
                return None
            return self._compute()

    def _compute(self) -> dict:
        lengths = [row[0] for row in self._window]
        words = [row[1] for row in self._window]
        products = [row[2] for row in self._window]
        features = self._profile["features"]
        return {
            TEXT_LENGTH: psi(
                features[TEXT_LENGTH]["proportions"],
                _numeric_proportions(lengths, features[TEXT_LENGTH]["edges"]),
            ),
            WORD_COUNT: psi(
                features[WORD_COUNT]["proportions"],
                _numeric_proportions(words, features[WORD_COUNT]["edges"]),
            ),
            PRODUCT_SHARE: psi(
                features[PRODUCT_SHARE]["proportions"],
                _categorical_proportions(products, features[PRODUCT_SHARE]["categories"]),
            ),
        }
