"""Inequality metrics for multi-agent economic analysis.

Gini coefficient, Theil index, wealth percentiles, etc.
"""

from __future__ import annotations

import numpy as np


def gini(values: np.ndarray) -> float:
    """Compute Gini coefficient.

    Args:
        values: (n,) array of values (wealth, income, etc.)

    Returns:
        Gini ∈ [0, 1], 0 = perfect equality
    """
    values = np.array(values, dtype=np.float64)
    values = np.maximum(values, 0)
    if len(values) <= 1 or np.sum(values) == 0:
        return 0.0
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_vals)) / (n * np.sum(sorted_vals)) - (n + 1) / n)


def theil_index(values: np.ndarray) -> float:
    """Compute Theil index (generalized entropy with α=1).

    Args:
        values: (n,) array of positive values

    Returns:
        Theil index
    """
    values = np.array(values, dtype=np.float64)
    values = np.maximum(values, 1e-12)
    if len(values) <= 1:
        return 0.0
    mean = np.mean(values)
    if mean <= 0:
        return 0.0
    return float(np.mean((values / mean) * np.log(values / mean)))


def wealth_percentiles(wealth: np.ndarray) -> dict:
    """Compute wealth distribution percentiles.

    Args:
        wealth: (n,) wealth array

    Returns:
        dict with p10, p25, p50, p75, p90, mean, std, min, max
    """
    w = np.array(wealth, dtype=np.float64)
    return {
        "p10": float(np.percentile(w, 10)),
        "p25": float(np.percentile(w, 25)),
        "p50": float(np.percentile(w, 50)),
        "p75": float(np.percentile(w, 75)),
        "p90": float(np.percentile(w, 90)),
        "mean": float(np.mean(w)),
        "std": float(np.std(w)),
        "min": float(np.min(w)),
        "max": float(np.max(w)),
    }


def concentration_ratio(values: np.ndarray, top_k: int = 3) -> float:
    """Share of total value held by top-k individuals.

    Args:
        values: (n,) value array
        top_k: Number of top individuals

    Returns:
        Ratio ∈ [0, 1]
    """
    total = np.sum(values)
    if total <= 0:
        return 0.0
    sorted_vals = np.sort(values)[::-1]
    k = min(top_k, len(values))
    return float(np.sum(sorted_vals[:k]) / total)
