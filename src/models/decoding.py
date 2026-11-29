"""Product-aware decoding of Issue-group probabilities.

An Issue group is only meaningful for some Products (for example "Closing an account" is not
a credit-reporting issue). V[g, p] = 1 when group g was seen with product p at least
`min_pair_count` times in TRAINING data. Two ways to use it:

* hard: keep only the groups valid for the predicted product (used for the top-1 answer);
* soft: weight each group by the probability mass of the products where it is valid
  (used for the top-3 list, so a wrong product guess cannot remove the right answer).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def renormalize(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return p / s


def build_valid_pairs(products, groups, product_classes, group_classes, min_pair_count: int = 5) -> np.ndarray:
    """Matrix of shape (n_groups, n_products) with 1.0 for valid (group, product) pairs."""
    counts = pd.DataFrame({"g": np.asarray(groups), "p": np.asarray(products)}).groupby(["g", "p"]).size()
    g_idx = {c: i for i, c in enumerate(group_classes)}
    p_idx = {c: i for i, c in enumerate(product_classes)}
    V = np.zeros((len(group_classes), len(product_classes)))
    for (g, p), n in counts.items():
        if n >= min_pair_count and g in g_idx and p in p_idx:
            V[g_idx[g], p_idx[p]] = 1.0
    V[V.sum(axis=1) == 0, :] = 1.0  # a group with no valid product must not be zeroed out
    return V


def decode_hard(proba: np.ndarray, prod_proba: np.ndarray, V: np.ndarray) -> np.ndarray:
    hat = prod_proba.argmax(axis=1)
    out = proba * V[:, hat].T
    none = out.sum(axis=1) == 0
    out[none] = proba[none]
    return renormalize(out)


def decode_soft(proba: np.ndarray, prod_proba: np.ndarray, V: np.ndarray) -> np.ndarray:
    return renormalize(proba * (prod_proba @ V.T))
