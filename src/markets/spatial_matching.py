"""Spatial matching for the multi-agent market.

Functions to compute pairwise distances between agents and to generate
locally constrained candidate trading pairs.
"""

import numpy as np


def compute_pairwise_distances(positions: np.ndarray) -> np.ndarray:
    """Compute the N×N Euclidean distance matrix from agent positions.

    Parameters
    ----------
    positions : np.ndarray, shape (N, 2)
        Row *i* gives the (x, y) co-ordinates of agent *i*.

    Returns
    -------
    np.ndarray, shape (N, N)
        dist[i, j] = ‖pos_i − pos_j‖₂.
    """
    # ‖p_i − p_j‖² = ‖p_i‖² + ‖p_j‖² − 2·p_i·p_j
    sq = np.sum(positions * positions, axis=1, keepdims=True)  # (N, 1)
    dist_sq = sq + sq.T - 2.0 * (positions @ positions.T)
    # clip tiny negative artefacts from finite precision
    dist_sq = np.maximum(dist_sq, 0.0)
    # explicitly zero the diagonal (self-distance)
    np.fill_diagonal(dist_sq, 0.0)
    return np.sqrt(dist_sq)


def find_local_trading_pairs(
    positions: np.ndarray,
    asks: np.ndarray,
    bids: np.ndarray,
    max_radius: float,
    inventories: np.ndarray,
    wealths: np.ndarray,
    good_idx: int,
    rng: np.random.Generator,
) -> list:
    """Find valid local trading pairs for a single good within *max_radius*.

    A pair (buyer, seller) is valid only when **all** of the following hold:

    * distance ≤ *max_radius*
    * seller inventory for the good > 0
    * buyer wealth > 0
    * buyer ≠ seller
    * bid_price > 0 and ask_price > 0

    Parameters
    ----------
    positions : np.ndarray, shape (N, 2)
        Agent positions.
    asks : np.ndarray, shape (N,)
        Ask prices posted by each agent for the given good.
    bids : np.ndarray, shape (N,)
        Bid prices posted by each agent for the given good.
    max_radius : float
        Maximum spatial separation for a valid trade.
    inventories : np.ndarray, shape (N,)
        Current inventory of the good held by each agent.
    wealths : np.ndarray, shape (N,)
        Current wealth of each agent.
    good_idx : int
        Index of the good (0 or 1) — used only for logging if needed.
    rng : np.random.Generator
        Random generator for tie-breaking / ordering.

    Returns
    -------
    list of tuple
        Each tuple is ``(buyer_id, seller_id, distance, bid_price, ask_price)``.
    """
    n = len(positions)
    candidates = []

    # Pre-compute distance matrix once
    dist = compute_pairwise_distances(positions)

    for buyer in range(n):
        if wealths[buyer] <= 0.0:
            continue
        bid = bids[buyer]
        if bid <= 0.0:
            continue

        for seller in range(n):
            if seller == buyer:
                continue
            if inventories[seller] <= 0.0:
                continue
            ask = asks[seller]
            if ask <= 0.0:
                continue

            d = dist[buyer, seller]
            if d <= max_radius:
                # Arbitrage check: buyer must be willing to pay at least the ask
                # (bargaining can still happen, but no trade if bid < ask)
                if bid < ask:
                    continue
                candidates.append((buyer, seller, d, bid, ask))

    # Shuffle to avoid systematic order bias
    rng.shuffle(candidates)
    return candidates


def generate_candidate_pairs(
    positions: np.ndarray,
    asks_A: np.ndarray,
    asks_B: np.ndarray,
    bids_A: np.ndarray,
    bids_B: np.ndarray,
    max_radius: float,
    inventories_A: np.ndarray,
    inventories_B: np.ndarray,
    wealths: np.ndarray,
    rng: np.random.Generator,
) -> tuple:
    """Generate candidate trading pairs for both goods A and B.

    This is a convenience wrapper that calls :func:`find_local_trading_pairs`
    once per good and returns both lists.

    Parameters
    ----------
    positions : np.ndarray, shape (N, 2)
    asks_A, asks_B : np.ndarray, shape (N,)
    bids_A, bids_B : np.ndarray, shape (N,)
    max_radius : float
    inventories_A, inventories_B : np.ndarray, shape (N,)
    wealths : np.ndarray, shape (N,)
    rng : np.random.Generator

    Returns
    -------
    candidates_A : list of tuple
    candidates_B : list of tuple
    """
    candidates_A = find_local_trading_pairs(
        positions=positions,
        asks=asks_A,
        bids=bids_A,
        max_radius=max_radius,
        inventories=inventories_A,
        wealths=wealths,
        good_idx=0,
        rng=rng,
    )
    candidates_B = find_local_trading_pairs(
        positions=positions,
        asks=asks_B,
        bids=bids_B,
        max_radius=max_radius,
        inventories=inventories_B,
        wealths=wealths,
        good_idx=1,
        rng=rng,
    )
    return candidates_A, candidates_B
