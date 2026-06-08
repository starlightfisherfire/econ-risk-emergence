"""Market liquidity and efficiency metrics for the spatial market.

All functions accept NumPy arrays or plain Python data and return
dictionaries or scalars suitable for logging, plotting, and ablation
comparison.
"""

from __future__ import annotations

import numpy as np
from typing import Any


def compute_match_rate(n_candidates: int, n_trades: int) -> float:
    """Fraction of candidate pairs that resulted in a successful trade.

    Parameters
    ----------
    n_candidates : int
        Number of candidate trading pairs generated.
    n_trades : int
        Number of trades successfully executed.

    Returns
    -------
    float
        match_rate = n_trades / max(1, n_candidates), ∈ [0, 1].
    """
    return n_trades / max(1, n_candidates)


def compute_trade_volume(
    trade_logs: list[dict], good_names: list[str]
) -> dict[str, float]:
    """Total quantity traded per good over the episode.

    Parameters
    ----------
    trade_logs : list of dict
        Each trade record must contain keys ``"good"`` and ``"quantity"``.
    good_names : list of str
        List of good identifiers, e.g. ``["A", "B"]``.

    Returns
    -------
    dict[str, float]
        Mapping from good name → total quantity traded.
    """
    volumes: dict[str, float] = {g: 0.0 for g in good_names}
    for tl in trade_logs:
        g = tl.get("good", "")
        if g in volumes:
            volumes[g] += float(tl.get("quantity", 0.0))
    return volumes


def compute_average_transaction_distance(trade_logs: list[dict]) -> float:
    """Mean Euclidean distance of executed trades.

    Parameters
    ----------
    trade_logs : list of dict
        Each trade record must contain key ``"distance"``.

    Returns
    -------
    float
        Arithmetic mean of distances.  Returns 0.0 if *trade_logs* is empty.
    """
    if not trade_logs:
        return 0.0
    distances = np.array([tl.get("distance", 0.0) for tl in trade_logs], dtype=np.float64)
    return float(np.mean(distances))


def compute_unsatisfied_demand(
    bids: np.ndarray, asks: np.ndarray, n_trades_per_agent: np.ndarray
) -> int:
    """Count agents who posted a positive bid but executed zero trades.

    Parameters
    ----------
    bids : np.ndarray, shape (N,)
        Bid prices posted by each agent (for a single good).
    asks : np.ndarray, shape (N,)
        (Informational – not used in this function but included for API
        symmetry with other demand analyses.)
    n_trades_per_agent : np.ndarray, shape (N,)
        Number of trades each agent participated in (as buyer or seller).

    Returns
    -------
    int
        Number of agents with bid > 0 and n_trades == 0.
    """
    bids = np.asarray(bids, dtype=np.float64)
    n_trades_per_agent = np.asarray(n_trades_per_agent, dtype=np.float64)
    unsatisfied = (bids > 0.0) & (n_trades_per_agent == 0.0)  # noqa: F841
    return int(np.sum(unsatisfied))


def compute_failed_match_rate(
    n_candidates: int, n_trades: int, n_possible_pairs: int
) -> float:
    """Rate of candidate pairs that failed to clear, relative to all possible pairs.

    Parameters
    ----------
    n_candidates : int
        Number of candidate trading pairs.
    n_trades : int
        Number of executed trades.
    n_possible_pairs : int
        Upper bound on candidate pairs (e.g. N×(N−1) for full matching).

    Returns
    -------
    float
        failed_rate = (n_candidates − n_trades) / max(1, n_possible_pairs).
    """
    denominator = max(1, n_possible_pairs)
    return (n_candidates - n_trades) / denominator


def compute_price_statistics(
    price_history: list[float],
) -> dict[str, float]:
    """Basic descriptive statistics of a price time-series.

    Parameters
    ----------
    price_history : list of float
        Sequence of clearing prices over time.

    Returns
    -------
    dict
        Keys: ``"mean"``, ``"variance"``, ``"cv"`` (coefficient of variation),
        ``"min"``, ``"max"``, ``"n"`` (number of data points).
        Returns a dict of zeros/NaN-safe values when *price_history* is empty.
    """
    if not price_history:
        return {"mean": 0.0, "variance": 0.0, "cv": 0.0, "min": 0.0, "max": 0.0, "n": 0}

    arr = np.asarray(price_history, dtype=np.float64)
    mean = float(np.mean(arr))
    var = float(np.var(arr, ddof=0))
    cv = var / max(abs(mean), 1e-12)
    return {
        "mean": mean,
        "variance": var,
        "cv": cv,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": len(arr),
    }


def compute_regional_price_gap(
    prices_by_region: dict[int, list[float]],
) -> float:
    """Max − min difference of regional mean prices.

    Parameters
    ----------
    prices_by_region : dict
        Mapping from region id → list of clearing prices recorded in that region.

    Returns
    -------
    float
        max(regional means) − min(regional means).  0.0 if only one region
        or no data.
    """
    if not prices_by_region or len(prices_by_region) < 2:
        return 0.0

    region_means = []
    for prices in prices_by_region.values():
        if prices:
            region_means.append(float(np.mean(prices)))
    if len(region_means) < 2:
        return 0.0
    return max(region_means) - min(region_means)
