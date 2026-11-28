"""Tiny synthetic CFPB-like data for tests (no real complaint text)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# (product, issue, meaning-key). Same meaning-key = same vocabulary, different wording per product.
ISSUES = [
    ("Account", "Closing an account", "close"),
    ("Card", "Closing your account", "close"),
    ("Account", "Fees or interest", "fees"),
    ("Card", "Fees or interest", "fees"),
    ("Account", "Fraud or scam", "fraud"),
    ("Loan", "Fraud or scam", "fraud"),
    ("Card", "Trouble using the card", "use"),
    ("Account", "Trouble using your card", "use"),
    ("Loan", "Managing the loan", "manage"),
    ("Loan", "Rare thing", "rare"),
]
WEIGHTS = [10, 10, 14, 14, 10, 10, 8, 8, 12, 0.4]


def make_frame(n=4000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = np.array(WEIGHTS, dtype=float)
    pick = rng.choice(len(ISSUES), size=n, p=w / w.sum())
    texts, products, issues = [], [], []
    for i in pick:
        product, issue, key = ISSUES[i]
        tokens = [f"{key}{rng.integers(0, 6)}" for _ in range(8)]
        tokens += [f"prod{product}{rng.integers(0, 3)}" for _ in range(rng.integers(0, 3))]
        tokens += [f"noise{rng.integers(0, 150)}" for _ in range(25)]
        rng.shuffle(tokens)
        texts.append(" ".join(tokens))
        products.append(product)
        issues.append(issue)
    return pd.DataFrame(
        {
            "Complaint ID": np.arange(1, n + 1),
            "Product": products,
            "Issue": issues,
            "Consumer complaint narrative": texts,
        }
    )


def split_ids(n, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(1, n + 1))
    a, b = int(n * 0.7), int(n * 0.85)
    return ids[:a], ids[a:b], ids[b:]
