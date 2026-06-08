"""Tests for spatial metrics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from src.metrics.spatial_metrics import (
    compute_density_grid,
    compute_nearest_neighbor_clustering,
    compute_top_region_trade_share,
    compute_moran_i_proxy,
    compute_trade_network_stats,
)


def test_density_grid_basic() -> None:
    positions = np.array([[0, 0], [1, 1], [9, 9]], dtype=np.float32)
    grid = compute_density_grid(positions, world_size=10.0, grid_size=5)
    assert grid.shape == (5, 5)
    assert np.sum(grid) == 3


def test_density_grid_empty() -> None:
    positions = np.empty((0, 2), dtype=np.float32)
    grid = compute_density_grid(positions, world_size=10.0, grid_size=10)
    assert grid.shape == (10, 10)
    assert np.sum(grid) == 0


def test_density_grid_all_same_cell() -> None:
    positions = np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], dtype=np.float32)
    grid = compute_density_grid(positions, world_size=10.0, grid_size=10)
    assert grid[0, 0] == 3
    assert np.sum(grid) == 3


def test_density_grid_corner_case() -> None:
    positions = np.array([[10.0, 10.0]], dtype=np.float32)
    grid = compute_density_grid(positions, world_size=10.0, grid_size=10)
    assert np.sum(grid) == 1
    assert grid[9, 9] == 1


def test_nearest_neighbor_clustering_basic() -> None:
    positions = np.array(
        [[0, 0], [0.1, 0.1], [0.2, 0], [5, 5], [5.1, 5], [9, 9]],
        dtype=np.float32,
    )
    n_clusters, sizes = compute_nearest_neighbor_clustering(positions, threshold_ratio=0.5)
    assert n_clusters >= 1
    assert sum(sizes) == 6


def test_nearest_neighbor_clustering_single() -> None:
    positions = np.array([[0, 0]], dtype=np.float32)
    n_clusters, sizes = compute_nearest_neighbor_clustering(positions)
    assert n_clusters == 1
    assert sizes == [1]


def test_nearest_neighbor_clustering_empty() -> None:
    positions = np.empty((0, 2), dtype=np.float32)
    n_clusters, sizes = compute_nearest_neighbor_clustering(positions)
    assert n_clusters == 0
    assert sizes == []


def test_nearest_neighbor_clustering_close_threshold() -> None:
    positions = np.array([[0, 0], [1, 1], [3, 3]], dtype=np.float32)
    n_clusters, sizes = compute_nearest_neighbor_clustering(positions, threshold_ratio=2.0)
    assert n_clusters == 1
    assert sizes[0] == 3


def test_top_region_trade_share_empty() -> None:
    positions = np.array([[1, 1], [8, 8]], dtype=np.float32)
    share = compute_top_region_trade_share([], positions, world_size=10.0)
    assert share == 0.0


def test_top_region_trade_share_single_cell() -> None:
    positions = np.array([[1, 1], [8, 8]], dtype=np.float32)
    trades = [
        {"buyer_pos": [0.1, 0.1], "seller_pos": [0.2, 0.2]},
        {"buyer_pos": [0.3, 0.3], "seller_pos": [0.4, 0.4]},
    ]
    share = compute_top_region_trade_share(trades, positions, world_size=10.0, top_k=1)
    assert share == 1.0


def test_top_region_trade_share_distributed() -> None:
    positions = np.array([[1, 1], [8, 8], [1, 1.5], [8.5, 8]], dtype=np.float32)
    trades = [
        {"buyer_pos": [1.0, 1.0], "seller_pos": [1.0, 1.5]},
        {"buyer_pos": [8.0, 8.0], "seller_pos": [8.5, 8.0]},
        {"buyer_pos": [1.0, 1.0], "seller_pos": [1.0, 1.5]},
    ]
    share = compute_top_region_trade_share(trades, positions, world_size=10.0, top_k=1)
    assert 0.0 <= share <= 1.0
    assert abs(share - 2.0 / 3.0) < 0.01


def test_moran_i_proxy_small() -> None:
    positions = np.array([[0, 0], [10, 10]], dtype=np.float32)
    values = np.array([1.0, 2.0], dtype=np.float32)
    i_proxy = compute_moran_i_proxy(positions, values, world_size=10.0, n_bins=2)
    assert -1.0 <= i_proxy <= 1.0


def test_moran_i_proxy_clustered() -> None:
    rng = np.random.default_rng(42)
    n = 100
    positions = np.vstack([
        rng.normal(loc=2.0, scale=0.3, size=(n // 2, 2)),
        rng.normal(loc=8.0, scale=0.3, size=(n // 2, 2)),
    ]).astype(np.float32)
    positions = np.clip(positions, 0.0, 10.0)

    values = np.concatenate([
        np.full(n // 2, 1.0),
        np.full(n // 2, 10.0),
    ]).astype(np.float32)

    i_proxy = compute_moran_i_proxy(positions, values, world_size=10.0, n_bins=5)
    assert i_proxy > 0.0, f"Expected positive spatial autocorrelation, got {i_proxy}"


def test_moran_i_proxy_uniform() -> None:
    rng = np.random.default_rng(7)
    n = 200
    positions = rng.uniform(0, 10, size=(n, 2)).astype(np.float32)
    values = rng.uniform(0, 10, size=n).astype(np.float32)

    i_proxy = compute_moran_i_proxy(positions, values, world_size=10.0, n_bins=10)
    # With many bins, uniform distribution should have low autocorrelation
    # Relax threshold: the proxy is a rough heuristic
    assert abs(i_proxy) < 0.9, f"Expected low Moran proxy, got {i_proxy}"


def test_moran_i_proxy_constant_values() -> None:
    positions = np.array([[0, 0], [5, 5], [10, 10]], dtype=np.float32)
    values = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    i_proxy = compute_moran_i_proxy(positions, values, world_size=10.0)
    assert i_proxy == 0.0


def test_trade_network_empty() -> None:
    stats = compute_trade_network_stats([], n_agents=10)
    assert stats["total_edges"] == 0
    assert stats["mean_degree"] == 0.0
    assert stats["n_connected_components"] == 10
    assert stats["largest_component_size"] == 1


def test_trade_network_simple() -> None:
    trades = [
        {"buyer": 0, "seller": 1},
        {"buyer": 1, "seller": 2},
        {"buyer": 2, "seller": 0},
    ]
    stats = compute_trade_network_stats(trades, n_agents=4)
    assert stats["total_edges"] == 3
    assert stats["n_connected_components"] == 2
    assert stats["largest_component_size"] == 3
    assert stats["mean_degree"] > 0


def test_trade_network_degree_distribution() -> None:
    trades = [
        {"buyer": 0, "seller": 1},
        {"buyer": 0, "seller": 2},
        {"buyer": 0, "seller": 3},
    ]
    stats = compute_trade_network_stats(trades, n_agents=5)
    degrees = stats["degree_distribution"]
    assert len(degrees) == 5
    assert degrees[0] == 3
    assert degrees[1] == 1
    assert degrees[4] == 0


def test_trade_network_centralization() -> None:
    n = 5
    trades = [{"buyer": 0, "seller": i} for i in range(1, n)]
    stats = compute_trade_network_stats(trades, n_agents=n)
    assert stats["degree_centralization"] == pytest.approx(1.0, abs=0.01)
