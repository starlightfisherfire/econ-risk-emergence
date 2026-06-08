"""Spatial agglomeration and trade-network metrics.

Measures how unevenly agents and trades are distributed across space.
"""

from __future__ import annotations

import numpy as np
from typing import Any


def compute_density_grid(
    positions: np.ndarray, world_size: float, grid_size: int = 10
) -> np.ndarray:
    """2D histogram of agent positions.

    Parameters
    ----------
    positions : np.ndarray, shape (N, 2)
        (x, y) coordinates of each agent.
    world_size : float
        Side length of the square world.  Assumes [0, world_size) on both axes.
    grid_size : int
        Number of cells per axis; the returned grid is ``(grid_size, grid_size)``.

    Returns
    -------
    np.ndarray, shape (grid_size, grid_size)
        Count of agents in each cell.
    """
    positions = np.asarray(positions, dtype=np.float64)
    grid = np.zeros((grid_size, grid_size), dtype=np.int32)
    if len(positions) == 0:
        return grid

    # Avoid floating-point edge issues: clamp to [0, world_size - eps)
    eps = 1e-12
    cell_size = world_size / grid_size
    xs = np.clip((positions[:, 0] / cell_size).astype(np.int32), 0, grid_size - 1)
    ys = np.clip((positions[:, 1] / cell_size).astype(np.int32), 0, grid_size - 1)

    # Count per cell
    flat_idx = ys * grid_size + xs
    unique, counts = np.unique(flat_idx, return_counts=True)
    for idx, cnt in zip(unique, counts):
        grid[idx // grid_size, idx % grid_size] = cnt
    return grid


def compute_nearest_neighbor_clustering(
    positions: np.ndarray, threshold_ratio: float = 0.5
) -> tuple[int, list[int]]:
    """Simple density-based clustering using a distance threshold derived from
    the distribution of nearest-neighbour distances.

    Algorithm
    ---------
    1. Compute the nearest-neighbour distance for every agent.
    2. Set *threshold* = *threshold_ratio* × max(NN distance).
    3. Build an adjacency graph where two agents are connected iff their
       distance ≤ *threshold*.
    4. Extract connected components via iterative flood-fill (Union-Find
       style).

    Parameters
    ----------
    positions : np.ndarray, shape (N, 2)
    threshold_ratio : float
        Fraction of max nearest-neighbour distance to use as connection radius.

    Returns
    -------
    n_clusters : int
        Number of clusters.
    cluster_sizes : list of int
        Sizes of each cluster, sorted descending.
    """
    positions = np.asarray(positions, dtype=np.float64)
    n = len(positions)

    if n == 0:
        return 0, []
    if n == 1:
        return 1, [1]

    # Pairwise distances (full matrix)
    sq = np.sum(positions**2, axis=1, keepdims=True)  # (N, 1)
    dist_sq = sq + sq.T - 2.0 * (positions @ positions.T)
    dist_sq = np.maximum(dist_sq, 0.0)
    dist = np.sqrt(dist_sq)

    # Nearest neighbour distance per agent (exclude self)
    # Set diagonal to infinity
    np.fill_diagonal(dist, np.inf)
    nn_dist = np.min(dist, axis=1)

    # Threshold
    threshold = threshold_ratio * np.max(nn_dist)
    if threshold < 1e-12:
        return n, [1] * n

    # Build adjacency
    adj = dist <= threshold
    np.fill_diagonal(adj, False)

    # Union-Find / flood-fill
    visited = np.zeros(n, dtype=bool)
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        # BFS
        stack = [i]
        visited[i] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            neighbors = np.where(adj[node] & ~visited)[0]
            for nb in neighbors:
                visited[nb] = True
                stack.append(nb)
        clusters.append(size)

    clusters.sort(reverse=True)
    return len(clusters), clusters


def compute_top_region_trade_share(
    trade_logs: list[dict],
    positions: np.ndarray,
    world_size: float,
    top_k: int = 2,
    grid_size: int = 10,
) -> float:
    """Fraction of trades whose midpoint falls in the top-*k* densest grid cells.

    Uses the **trade midpoint** (average of buyer and seller positions) to
    locate each trade.  Grid cells are ranked by number of trades; the metric
    returns the share of all trades that occurred in the top-*k* cells.

    Parameters
    ----------
    trade_logs : list of dict
        Each record must contain ``"buyer_pos"`` and ``"seller_pos"`` keys,
        each a list/tuple ``[x, y]``.
    positions : np.ndarray, shape (N, 2)
        (Informational – unused in computation but included in API for
        caller convenience.)
    world_size : float
        Side length of the square world.
    top_k : int
        How many of the highest-trade-volume cells to sum.
    grid_size : int
        Grid resolution (cells per axis).

    Returns
    -------
    float
        Share ∈ [0, 1].  0.0 if no trades.
    """
    del positions  # kept for API parity

    if not trade_logs:
        return 0.0

    cell_size = world_size / grid_size
    trade_counts = np.zeros((grid_size, grid_size), dtype=np.int32)

    for tl in trade_logs:
        bp = tl.get("buyer_pos", [0.0, 0.0])
        sp = tl.get("seller_pos", [0.0, 0.0])
        mx = (bp[0] + sp[0]) / 2.0
        my = (bp[1] + sp[1]) / 2.0
        cx = min(int(mx / cell_size), grid_size - 1)
        cy = min(int(my / cell_size), grid_size - 1)
        trade_counts[cy, cx] += 1

    # Top-k cells by trade count
    flat = trade_counts.flatten()
    flat.sort()
    top_volume = int(np.sum(flat[-top_k:]))
    total_volume = int(np.sum(flat))
    return top_volume / max(1, total_volume)


def compute_moran_i_proxy(
    positions: np.ndarray,
    values: np.ndarray,
    world_size: float,
    n_bins: int = 5,
) -> float:
    """Simple Moran's I proxy using binned spatial autocorrelation.

    Agents are binned spatially (grid); within each bin the mean of *values*
    is computed.  The variance of bin-means relative to global variance gives
    a rough estimate of spatial autocorrelation.

    Parameters
    ----------
    positions : np.ndarray, shape (N, 2)
    values : np.ndarray, shape (N,)
        The variable whose spatial autocorrelation is of interest
        (e.g. wealth, energy, inventory).
    world_size : float
    n_bins : int
        Number of bins per axis.

    Returns
    -------
    float
        Proxy for Moran's I in [−1, 1] (roughly).  Higher → more spatial
        clustering of *values*.
    """
    positions = np.asarray(positions, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n = len(positions)

    if n < 3:
        return 0.0

    global_var = float(np.var(values))
    if global_var < 1e-12:
        return 0.0

    cell_size = world_size / n_bins
    bin_means = np.zeros((n_bins, n_bins), dtype=np.float64)
    bin_counts = np.zeros((n_bins, n_bins), dtype=np.int32)

    for i in range(n):
        cx = min(int(positions[i, 0] / cell_size), n_bins - 1)
        cy = min(int(positions[i, 1] / cell_size), n_bins - 1)
        bin_means[cy, cx] += values[i]
        bin_counts[cy, cx] += 1

    # Prevent division by zero
    bin_counts = np.maximum(bin_counts, 1)
    bin_means /= bin_counts

    # Weighted variance of bin means
    total_count = np.sum(bin_counts)
    weights = bin_counts.astype(np.float64) / total_count
    flat_means = bin_means.flatten()
    flat_weights = weights.flatten()
    grand_mean = float(np.average(flat_means, weights=flat_weights))

    between_var = float(np.sum(weights * (bin_means - grand_mean) ** 2))

    # Normalised: between-var / total-var, remapped to roughly [-1, 1]
    # High between_var / global_var → spatial clustering
    ratio = between_var / global_var
    # Map roughly: ratio=0 → I=-1 (dispersion), ratio=1 → I=1 (clustering)
    # Use a sigmoid-like mapping
    i_proxy = 2.0 * ratio - 1.0
    return float(np.clip(i_proxy, -1.0, 1.0))


def compute_trade_network_stats(
    trade_logs: list[dict], n_agents: int
) -> dict[str, Any]:
    """Build an undirected trade network and return summary statistics.

    Nodes are agents; edges are placed between buyer and seller for each
    executed trade.  Multiple trades between the same pair are counted with
    edge weight.

    Parameters
    ----------
    trade_logs : list of dict
        Each record must contain ``"buyer"`` and ``"seller"`` keys (agent
        indices).
    n_agents : int
        Total number of agents.

    Returns
    -------
    dict
        Keys:
        - ``degree_distribution`` : list of int (degree per agent)
        - ``degree_centralization`` : float (ratio of max degree to total edges)
        - ``n_connected_components`` : int
        - ``largest_component_size`` : int
        - ``total_edges`` : int
        - ``mean_degree`` : float
    """
    # Adjacency matrix (weighted)
    adj = np.zeros((n_agents, n_agents), dtype=np.int32)
    for tl in trade_logs:
        b = int(tl.get("buyer", -1))
        s = int(tl.get("seller", -1))
        if 0 <= b < n_agents and 0 <= s < n_agents and b != s:
            adj[b, s] += 1
            adj[s, b] += 1

    # Degrees
    degrees = np.sum(adj > 0, axis=1).astype(np.int32)
    total_edges = int(np.sum(degrees)) // 2  # each edge counted twice
    mean_degree = float(np.mean(degrees)) if n_agents > 0 else 0.0
    max_degree = int(np.max(degrees)) if n_agents > 0 else 0

    degree_centralization = (max_degree / max(1, total_edges)) if total_edges > 0 else 0.0

    # Connected components (BFS on binary adjacency)
    binary_adj = (adj > 0).astype(bool)
    visited = np.zeros(n_agents, dtype=bool)
    components = []
    for i in range(n_agents):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp_size = 0
        while stack:
            node = stack.pop()
            comp_size += 1
            neighbors = np.where(binary_adj[node] & ~visited)[0]
            for nb in neighbors:
                visited[nb] = True
                stack.append(nb)
        components.append(comp_size)

    largest_component = max(components) if components else 0

    return {
        "degree_distribution": degrees.tolist(),
        "degree_centralization": degree_centralization,
        "n_connected_components": len(components),
        "largest_component_size": largest_component,
        "total_edges": total_edges,
        "mean_degree": mean_degree,
    }
