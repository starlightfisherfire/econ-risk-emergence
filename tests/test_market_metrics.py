"""Tests for market metrics (match_rate, trade_volume, price_statistics, etc.)."""

import pytest
import numpy as np
from src.metrics.market_metrics import (
    compute_match_rate,
    compute_trade_volume,
    compute_average_transaction_distance,
    compute_unsatisfied_demand,
    compute_failed_match_rate,
    compute_price_statistics,
    compute_regional_price_gap,
)


class TestMatchRate:
    """Tests for compute_match_rate."""

    def test_perfect_match(self):
        assert compute_match_rate(10, 10) == 1.0

    def test_half_match(self):
        assert compute_match_rate(10, 5) == 0.5

    def test_no_trades(self):
        assert compute_match_rate(10, 0) == 0.0

    def test_zero_candidates(self):
        """Should not divide by zero."""
        result = compute_match_rate(0, 5)
        assert result == 5.0  # n_trades / max(1, 0) = 5/1

    def test_zero_both(self):
        assert compute_match_rate(0, 0) == 0.0


class TestTradeVolume:
    """Tests for compute_trade_volume."""

    def test_empty_logs(self):
        volumes = compute_trade_volume([], ["A", "B"])
        assert volumes == {"A": 0.0, "B": 0.0}

    def test_single_good(self):
        logs = [
            {"good": "A", "quantity": 2.5},
            {"good": "A", "quantity": 1.0},
        ]
        volumes = compute_trade_volume(logs, ["A", "B"])
        assert volumes["A"] == 3.5
        assert volumes["B"] == 0.0

    def test_mixed_goods(self):
        logs = [
            {"good": "A", "quantity": 1.0},
            {"good": "B", "quantity": 2.0},
            {"good": "A", "quantity": 3.0},
        ]
        volumes = compute_trade_volume(logs, ["A", "B"])
        assert volumes["A"] == 4.0
        assert volumes["B"] == 2.0

    def test_missing_good_in_log(self):
        """Trade for unknown good should be ignored."""
        logs = [
            {"good": "A", "quantity": 1.0},
            {"good": "C", "quantity": 99.0},  # Not in good_names
        ]
        volumes = compute_trade_volume(logs, ["A", "B"])
        assert volumes["A"] == 1.0
        assert volumes["B"] == 0.0

    def test_missing_quantity_field(self):
        """Missing quantity should default to 0."""
        logs = [{"good": "A"}]  # No quantity key
        volumes = compute_trade_volume(logs, ["A"])
        assert volumes["A"] == 0.0


class TestAverageTransactionDistance:
    """Tests for compute_average_transaction_distance."""

    def test_empty(self):
        assert compute_average_transaction_distance([]) == 0.0

    def test_single_trade(self):
        logs = [{"distance": 5.0}]
        assert compute_average_transaction_distance(logs) == 5.0

    def test_multiple_trades(self):
        logs = [
            {"distance": 2.0},
            {"distance": 4.0},
            {"distance": 6.0},
        ]
        assert compute_average_transaction_distance(logs) == 4.0

    def test_missing_distance(self):
        """Missing distance should default to 0."""
        logs = [{"other": 5}]
        assert compute_average_transaction_distance(logs) == 0.0


class TestUnsatisfiedDemand:
    """Tests for compute_unsatisfied_demand."""

    def test_all_satisfied(self):
        bids = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        asks = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        n_trades = np.array([2, 1, 0], dtype=np.float32)

        # Agent 0: bid>0, traded>0 → satisfied
        # Agent 1: bid>0, traded>0 → satisfied
        # Agent 2: bid=0 → not counted
        unsatisfied = compute_unsatisfied_demand(bids, asks, n_trades)
        assert unsatisfied == 0

    def test_some_unsatisfied(self):
        bids = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        asks = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        n_trades = np.array([0, 3, 0], dtype=np.float32)

        # Agents 0,2: bid>0 but no trades → unsatisfied
        unsatisfied = compute_unsatisfied_demand(bids, asks, n_trades)
        assert unsatisfied == 2

    def test_empty_arrays(self):
        unsatisfied = compute_unsatisfied_demand(
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )
        assert unsatisfied == 0


class TestFailedMatchRate:
    """Tests for compute_failed_match_rate."""

    def test_all_succeed(self):
        rate = compute_failed_match_rate(10, 10, 100)
        assert rate == 0.0

    def test_half_fail(self):
        rate = compute_failed_match_rate(10, 5, 100)
        assert rate == 5.0 / 100  # (10-5)/100 = 0.05

    def test_zero_possible_pairs(self):
        rate = compute_failed_match_rate(10, 5, 0)
        assert rate == 5.0  # (10-5)/1


class TestPriceStatistics:
    """Tests for compute_price_statistics."""

    def test_empty_history(self):
        stats = compute_price_statistics([])
        assert stats["n"] == 0
        assert stats["mean"] == 0.0
        assert stats["variance"] == 0.0

    def test_single_value(self):
        stats = compute_price_statistics([5.0])
        assert stats["n"] == 1
        assert stats["mean"] == 5.0
        assert stats["variance"] == 0.0
        assert stats["min"] == 5.0
        assert stats["max"] == 5.0

    def test_multiple_values(self):
        stats = compute_price_statistics([1.0, 2.0, 3.0, 4.0, 5.0])
        assert stats["n"] == 5
        assert stats["mean"] == 3.0
        assert stats["variance"] == 2.0  # pop var (ddof=0): ((1-3)^2+...+(5-3)^2)/5 = 10/5=2
        assert stats["min"] == 1.0
        assert stats["max"] == 5.0
        # CV = variance / |mean| = 2/3 ≈ 0.667
        assert np.isclose(stats["cv"], 2.0 / 3.0)

    def test_zero_mean_cv(self):
        """CV should handle zero mean gracefully."""
        stats = compute_price_statistics([-1.0, 1.0])
        # mean=0, var=1, cv = 1 / max(|0|, 1e-12) ≈ 1e12
        assert stats["mean"] == 0.0
        assert stats["cv"] >= 0.0  # Should not crash

    def test_negative_prices(self):
        """Should handle negative prices."""
        stats = compute_price_statistics([-5.0, -3.0, -1.0])
        assert stats["min"] == -5.0
        assert stats["max"] == -1.0
        assert stats["mean"] == -3.0


class TestRegionalPriceGap:
    """Tests for compute_regional_price_gap."""

    def test_single_region(self):
        gap = compute_regional_price_gap({0: [1.0, 2.0, 3.0]})
        assert gap == 0.0

    def test_empty_regions(self):
        gap = compute_regional_price_gap({})
        assert gap == 0.0

    def test_two_regions(self):
        prices = {
            0: [1.0, 1.0, 1.0],  # mean=1.0
            1: [5.0, 5.0, 5.0],  # mean=5.0
        }
        gap = compute_regional_price_gap(prices)
        assert gap == 4.0

    def test_region_with_no_prices(self):
        prices = {
            0: [1.0, 2.0],
            1: [],              # Empty → excluded from computation
        }
        gap = compute_regional_price_gap(prices)
        assert gap == 0.0  # Only one region with data

    def test_three_regions(self):
        prices = {
            0: [10.0, 10.0],  # mean=10
            1: [5.0, 5.0],    # mean=5
            2: [1.0, 1.0],    # mean=1
        }
        gap = compute_regional_price_gap(prices)
        assert gap == 9.0  # 10 - 1
