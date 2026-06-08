"""Metrics module — spatial market, market liquidity, equilibrium, inequality, and network metrics."""

from .market_metrics import (
    compute_match_rate,
    compute_trade_volume,
    compute_average_transaction_distance,
    compute_unsatisfied_demand,
    compute_failed_match_rate,
    compute_price_statistics,
    compute_regional_price_gap,
)
from .spatial_metrics import (
    compute_density_grid,
    compute_nearest_neighbor_clustering,
    compute_top_region_trade_share,
    compute_moran_i_proxy,
    compute_trade_network_stats,
)
from .equilibrium_metrics import (
    compute_price_dispersion,
    check_law_of_one_price_proxy,
    compute_gini,
    compute_survival_welfare,
    compute_market_summary,
)

__all__ = [
    # Market
    "compute_match_rate",
    "compute_trade_volume",
    "compute_average_transaction_distance",
    "compute_unsatisfied_demand",
    "compute_failed_match_rate",
    "compute_price_statistics",
    "compute_regional_price_gap",
    # Spatial
    "compute_density_grid",
    "compute_nearest_neighbor_clustering",
    "compute_top_region_trade_share",
    "compute_moran_i_proxy",
    "compute_trade_network_stats",
    # Equilibrium
    "compute_price_dispersion",
    "check_law_of_one_price_proxy",
    "compute_gini",
    "compute_survival_welfare",
    "compute_market_summary",
]
