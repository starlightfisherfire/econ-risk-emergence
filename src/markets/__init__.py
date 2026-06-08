"""Spatial market module for multi-agent economic simulations.

Submodules
----------
transaction_costs : Compute costs that grow with inter-agent distance.
spatial_matching  : Build candidate trading pairs from positions and orders.
bargaining        : Execute trades via Nash-bargaining clearing.
price_book        : Record and query price history.
"""

from .transaction_costs import compute_transaction_cost
from .spatial_matching import (
    compute_pairwise_distances,
    find_local_trading_pairs,
    generate_candidate_pairs,
)
from .bargaining import execute_bargain, execute_trades
from .price_book import PriceBook

__all__ = [
    "compute_transaction_cost",
    "compute_pairwise_distances",
    "find_local_trading_pairs",
    "generate_candidate_pairs",
    "execute_bargain",
    "execute_trades",
    "PriceBook",
]
