"""Network metrics — placeholder for future spatial/trade network analysis.

Direction 3 will implement spatial local matching and network structure.
For Direction 2, this module provides stub functions.
"""

from __future__ import annotations

import numpy as np


def trade_network_summary(
    trade_matrix: np.ndarray | None = None,
    n_agents: int = 0,
) -> dict:
    """Placeholder: summarize trade network structure.

    Args:
        trade_matrix: (n_agents, n_agents) trade volume matrix (optional)
        n_agents: Number of agents

    Returns:
        dict with network metrics (empty for now)
    """
    return {
        "trade_volume_total": 0.0,
        "trade_degree_mean": 0.0,
        "trade_clustering": 0.0,
        "note": "Full network metrics deferred to Direction 3.",
    }
