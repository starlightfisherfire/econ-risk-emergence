"""Tests for spatial matching module."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from src.markets.spatial_matching import (
    compute_pairwise_distances,
    find_local_trading_pairs,
    generate_candidate_pairs,
)


# ---------------------------------------------------------------------------
# Pairwise distances
# ---------------------------------------------------------------------------


def test_pairwise_distances_small() -> None:
    positions = np.array([[0, 0], [3, 4], [6, 8]], dtype=np.float32)
    dists = compute_pairwise_distances(positions)

    assert dists.shape == (3, 3)
    assert dists[0, 0] == 0.0
    assert dists[1, 1] == 0.0
    assert dists[2, 2] == 0.0
    assert abs(dists[0, 1] - 5.0) < 0.01
    assert abs(dists[0, 2] - 10.0) < 0.01
    assert abs(dists[1, 2] - 5.0) < 0.01


def test_pairwise_distances_symmetric() -> None:
    rng = np.random.default_rng(42)
    positions = rng.uniform(0, 10, size=(20, 2)).astype(np.float32)
    dists = compute_pairwise_distances(positions)

    assert dists.shape == (20, 20)
    np.testing.assert_array_almost_equal(dists, dists.T)

    # Diagonal must be exactly zero
    diag_vals = np.diag(dists)
    assert np.all(diag_vals == 0.0), f"Non-zero diagonal: {diag_vals}"


def test_pairwise_distances_nonnegative() -> None:
    rng = np.random.default_rng(7)
    positions = rng.uniform(0, 5, size=(10, 2)).astype(np.float32)
    dists = compute_pairwise_distances(positions)
    assert np.all(dists >= 0.0)


def test_pairwise_distances_triangle_inequality() -> None:
    positions = np.array([[0, 0], [1, 1], [2, 0]], dtype=np.float32)
    dists = compute_pairwise_distances(positions)
    # d(0,2) <= d(0,1) + d(1,2)
    assert dists[0, 2] <= dists[0, 1] + dists[1, 2] + 1e-6


# ---------------------------------------------------------------------------
# Find local trading pairs
# ---------------------------------------------------------------------------


def test_find_local_trading_pairs_basic() -> None:
    rng = np.random.default_rng(0)
    positions = np.array([[0, 0], [0.5, 0], [3, 3]], dtype=np.float32)
    asks = np.array([1.0, 0.9, 1.1], dtype=np.float32)
    bids = np.array([1.2, 1.0, 0.8], dtype=np.float32)
    inventories = np.array([5.0, 3.0, 0.0], dtype=np.float32)
    wealths = np.array([10.0, 10.0, 10.0], dtype=np.float32)

    pairs = find_local_trading_pairs(
        positions=positions,
        asks=asks,
        bids=bids,
        max_radius=1.0,
        inventories=inventories,
        wealths=wealths,
        good_idx=0,
        rng=rng,
    )

    for buyer, seller, dist, bid, ask in pairs:
        assert dist <= 1.0, f"Distance {dist} > max_radius"
        assert buyer != seller
        assert wealths[buyer] > 0
        assert inventories[seller] > 0
        assert bid > 0 and ask > 0


def test_find_local_trading_pairs_empty_when_no_inventory() -> None:
    rng = np.random.default_rng(0)
    positions = np.array([[0, 0], [0.5, 0]], dtype=np.float32)
    asks = np.array([1.0, 0.9], dtype=np.float32)
    bids = np.array([1.2, 1.0], dtype=np.float32)
    inventories = np.array([0.0, 0.0], dtype=np.float32)
    wealths = np.array([10.0, 10.0], dtype=np.float32)

    pairs = find_local_trading_pairs(
        positions, asks, bids, max_radius=1.0,
        inventories=inventories, wealths=wealths, good_idx=0, rng=rng,
    )
    assert len(pairs) == 0


def test_find_local_trading_pairs_empty_when_no_wealth() -> None:
    rng = np.random.default_rng(0)
    positions = np.array([[0, 0], [0.5, 0]], dtype=np.float32)
    asks = np.array([1.0, 0.9], dtype=np.float32)
    bids = np.array([1.2, 1.0], dtype=np.float32)
    inventories = np.array([5.0, 5.0], dtype=np.float32)
    wealths = np.array([0.0, 0.0], dtype=np.float32)

    pairs = find_local_trading_pairs(
        positions, asks, bids, max_radius=1.0,
        inventories=inventories, wealths=wealths, good_idx=0, rng=rng,
    )
    assert len(pairs) == 0


def test_find_local_trading_pairs_respects_radius() -> None:
    rng = np.random.default_rng(0)
    positions = np.array([[0, 0], [0.3, 0.3], [100, 100]], dtype=np.float32)
    asks = np.array([0.8, 0.9, 0.9], dtype=np.float32)
    bids = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    inventories = np.array([10.0, 10.0, 10.0], dtype=np.float32)
    wealths = np.array([10.0, 10.0, 10.0], dtype=np.float32)

    pairs = find_local_trading_pairs(
        positions, asks, bids, max_radius=1.0,
        inventories=inventories, wealths=wealths, good_idx=0, rng=rng,
    )

    for buyer, seller, dist, bid, ask in pairs:
        assert dist <= 1.0
        assert buyer != 2
        assert seller != 2


# ---------------------------------------------------------------------------
# Generate candidate pairs
# ---------------------------------------------------------------------------


def test_generate_candidate_pairs() -> None:
    rng = np.random.default_rng(0)
    n = 8
    positions = rng.uniform(0, 5, size=(n, 2)).astype(np.float32)
    asks_A = np.ones(n, dtype=np.float32)
    asks_B = np.ones(n, dtype=np.float32)
    bids_A = np.ones(n, dtype=np.float32) * 0.9
    bids_B = np.ones(n, dtype=np.float32) * 0.9
    inv_A = np.ones(n, dtype=np.float32) * 5.0
    inv_B = np.ones(n, dtype=np.float32) * 5.0
    wealths = np.ones(n, dtype=np.float32) * 10.0

    cands_A, cands_B = generate_candidate_pairs(
        positions, asks_A, asks_B, bids_A, bids_B,
        max_radius=2.0,
        inventories_A=inv_A, inventories_B=inv_B,
        wealths=wealths, rng=rng,
    )

    assert isinstance(cands_A, list)
    assert isinstance(cands_B, list)

    for buyer, seller, dist, bid_price, ask_price in cands_A + cands_B:
        assert 0 <= buyer < n
        assert 0 <= seller < n
        assert buyer != seller
        assert dist <= 2.0 + 1e-6


def test_generate_candidate_pairs_no_cross_contamination() -> None:
    rng = np.random.default_rng(1)
    n = 4
    positions = np.array([[0, 0], [0.5, 0], [1, 0], [1.5, 0]], dtype=np.float32)
    asks_A = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    asks_B = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    bids_A = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    bids_B = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    inv_A = np.array([5.0, 0.0, 0.0, 0.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0, 0.0, 5.0], dtype=np.float32)
    wealths = np.ones(n, dtype=np.float32) * 10.0

    cands_A, cands_B = generate_candidate_pairs(
        positions, asks_A, asks_B, bids_A, bids_B,
        max_radius=10.0,
        inventories_A=inv_A, inventories_B=inv_B,
        wealths=wealths, rng=rng,
    )

    for buyer, seller, dist, bid, ask in cands_A:
        assert inv_A[seller] > 0
        assert wealths[buyer] > 0

    for buyer, seller, dist, bid, ask in cands_B:
        assert inv_B[seller] > 0
