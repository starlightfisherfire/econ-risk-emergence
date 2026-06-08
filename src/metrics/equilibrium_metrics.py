"""Equilibrium convergence and welfare metrics.

These functions analyse whether spatially-segmented markets converge toward
a unified price (law of one price), and measure overall welfare and 
inequality.
"""

from __future__ import annotations

import numpy as np
from typing import Any

from .market_metrics import (
    compute_match_rate,
    compute_trade_volume,
    compute_average_transaction_distance,
    compute_price_statistics,
)
from .spatial_metrics import (
    compute_density_grid,
    compute_nearest_neighbor_clustering,
    compute_top_region_trade_share,
    compute_moran_i_proxy,
    compute_trade_network_stats,
)


# ---------------------------------------------------------------------------
# Price convergence
# ---------------------------------------------------------------------------


def compute_price_dispersion(
    price_history_A: list[float], price_history_B: list[float]
) -> dict[str, dict[str, float]]:
    """Variance and CV of clearing prices for each good."""
    stats_A = compute_price_statistics(price_history_A)
    stats_B = compute_price_statistics(price_history_B)
    return {
        "A": {"variance": stats_A["variance"], "cv": stats_A["cv"]},
        "B": {"variance": stats_B["variance"], "cv": stats_B["cv"]},
    }


def check_law_of_one_price_proxy(
    price_variance: list[float], window: int = 20, threshold: float = 0.01
) -> dict[str, Any]:
    """Weak convergence signal for Law of One Price (LOP)."""
    if len(price_variance) < window:
        return {"converged": False, "trailing_variance": float("nan"), "trend": 0.0}

    trailing = price_variance[-window:]
    mean_trailing = float(np.mean(trailing))
    converged = mean_trailing < threshold

    if len(price_variance) >= 2 * window:
        older = price_variance[-2 * window : -window]
        newer = price_variance[-window:]
        trend = float(np.mean(newer) - np.mean(older))
    else:
        trend = float(np.mean(trailing[-window // 2 :]) - np.mean(trailing[: window // 2]))

    return {
        "converged": converged,
        "trailing_variance": mean_trailing,
        "trend": trend,
    }


# ---------------------------------------------------------------------------
# Inequality & welfare
# ---------------------------------------------------------------------------


def compute_gini(values: np.ndarray) -> float:
    """Gini coefficient of a distribution."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 2:
        return 0.0

    mean = np.mean(values)
    if mean < 1e-12:
        return 0.0

    sorted_vals = np.sort(values)
    index = np.arange(1, n + 1, dtype=np.float64)
    numerator = 2.0 * np.sum(index * sorted_vals)
    denominator = n * np.sum(sorted_vals)
    gini = numerator / denominator - (n + 1) / n
    return float(max(0.0, gini))


def compute_survival_welfare(
    alive: np.ndarray,
    wealths: np.ndarray,
    energies: np.ndarray,
    inventories_A: np.ndarray | None = None,
    inventories_B: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute survival and welfare summary statistics."""
    alive = np.asarray(alive, dtype=bool)
    wealths = np.asarray(wealths, dtype=np.float64)
    energies = np.asarray(energies, dtype=np.float64)

    alive_count = int(np.sum(alive))
    n = len(alive)

    survival_rate = alive_count / max(1, n)

    if alive_count == 0:
        return {
            "survival_rate": survival_rate,
            "mean_energy": 0.0,
            "mean_wealth": 0.0,
            "gini_wealth": 0.0,
            "total_wealth": 0.0,
        }

    alive_energy = energies[alive]
    alive_wealth = wealths[alive]

    if inventories_A is not None:
        alive_wealth = alive_wealth + np.asarray(inventories_A, dtype=np.float64)[alive]
    if inventories_B is not None:
        alive_wealth = alive_wealth + np.asarray(inventories_B, dtype=np.float64)[alive]

    return {
        "survival_rate": survival_rate,
        "mean_energy": float(np.mean(alive_energy)),
        "mean_wealth": float(np.mean(alive_wealth)),
        "gini_wealth": compute_gini(alive_wealth),
        "total_wealth": float(np.sum(alive_wealth)),
    }


# ---------------------------------------------------------------------------
# Market summary (master aggregator)
# ---------------------------------------------------------------------------


def compute_market_summary(
    trade_logs: list[dict],
    positions: np.ndarray,
    alive: np.ndarray,
    wealths: np.ndarray,
    energies: np.ndarray,
    price_history_A: list[float],
    price_history_B: list[float],
    world_size: float,
    good_names: list[str],
    n_agents: int,
    transaction_cost_mode: str = "linear",
    kappa: float = 0.1,
    inventories_A: np.ndarray | None = None,
    inventories_B: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full market summary aggregating all sub-metrics."""
    n_trades = len(trade_logs)
    n_candidates = n_trades

    volumes = compute_trade_volume(trade_logs, good_names)
    avg_dist = compute_average_transaction_distance(trade_logs)

    price_stats_A = compute_price_statistics(price_history_A)
    price_stats_B = compute_price_statistics(price_history_B)

    combined_prices = price_history_A + price_history_B
    price_dispersion = compute_price_dispersion(price_history_A, price_history_B)

    if len(price_history_A) >= 20:
        step_variances = []
        min_len = min(len(price_history_A), len(price_history_B))
        if min_len >= 10:
            for i in range(0, min_len - 5, 5):
                chunk_A = price_history_A[i : i + 5]
                chunk_B = price_history_B[i : i + 5]
                pool = chunk_A + chunk_B
                if len(pool) >= 3:
                    step_variances.append(float(np.var(pool)))
        lop = check_law_of_one_price_proxy(step_variances if step_variances else [float(np.var(combined_prices))])
    else:
        lop = {"converged": False, "trailing_variance": float("nan"), "trend": 0.0}

    density_grid = compute_density_grid(positions, world_size)
    n_clusters, cluster_sizes = compute_nearest_neighbor_clustering(positions)
    top_share = compute_top_region_trade_share(trade_logs, positions, world_size)
    moran_wealth = compute_moran_i_proxy(positions, wealths, world_size)

    welfare = compute_survival_welfare(alive, wealths, energies, inventories_A, inventories_B)

    network = compute_trade_network_stats(trade_logs, n_agents)

    return {
        "liquidity": {
            "n_trades": n_trades,
            "n_candidates": n_candidates,
            "match_rate": compute_match_rate(n_candidates, n_trades),
            "trade_volume": volumes,
            "avg_transaction_distance": avg_dist,
        },
        "spatial": {
            "n_clusters": n_clusters,
            "cluster_sizes": cluster_sizes,
            "top_region_trade_share": top_share,
            "moran_wealth_proxy": moran_wealth,
            "density_grid_max": int(np.max(density_grid)),
            "density_grid_cv": float(np.std(density_grid) / max(np.mean(density_grid), 1e-12)),
        },
        "prices": {
            "A": price_stats_A,
            "B": price_stats_B,
            "price_dispersion": price_dispersion,
            "law_of_one_price": lop,
        },
        "inequality": {
            "gini_wealth": welfare["gini_wealth"],
        },
        "survival": welfare,
        "network": network,
        "meta": {
            "transaction_cost_mode": transaction_cost_mode,
            "kappa": kappa,
            "n_agents": n_agents,
            "world_size": world_size,
            "good_names": good_names,
        },
    }
