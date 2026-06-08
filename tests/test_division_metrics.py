"""Tests for division of labor metrics."""

import pytest
import numpy as np
from src.metrics.division_metrics import (
    trait_specialization_metrics,
    behavioral_specialization_metrics,
    role_clustering_metrics,
    welfare_productivity_metrics,
    gini_coefficient,
    compute_all_metrics,
)
from src.metrics.inequality_metrics import (
    gini as gini2,
    theil_index,
    wealth_percentiles,
    concentration_ratio,
)


class TestGiniCoefficient:
    """Gini coefficient tests."""

    def test_perfect_equality(self):
        values = np.array([1.0, 1.0, 1.0, 1.0])
        assert gini_coefficient(values) == 0.0

    def test_perfect_inequality(self):
        values = np.array([0.0, 0.0, 0.0, 100.0])
        g = gini_coefficient(values)
        assert g > 0.7, f"Gini should be close to 1 for extreme inequality, got {g}"

    def test_single_value(self):
        assert gini_coefficient(np.array([5.0])) == 0.0

    def test_empty(self):
        assert gini_coefficient(np.array([])) == 0.0

    def test_all_zeros(self):
        assert gini_coefficient(np.zeros(5)) == 0.0


class TestTraitSpecializationMetrics:
    """Trait specialization metric tests."""

    def test_no_variance(self):
        traits = np.ones((10, 2), dtype=np.float32)
        metrics = trait_specialization_metrics(traits)
        assert metrics["trait_variance"] == 0.0

    def test_high_variance(self):
        traits = np.array([
            [-1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
        ], dtype=np.float32)
        metrics = trait_specialization_metrics(traits)
        assert metrics["trait_variance"] > 0.5

    def test_pairwise_distance(self):
        traits = np.array([
            [-1.0, -1.0],
            [1.0, 1.0],
        ], dtype=np.float32)
        metrics = trait_specialization_metrics(traits)
        # Distance between (-1,-1) and (1,1) = sqrt(8) ≈ 2.828
        assert metrics["mean_pairwise_trait_distance"] > 2.0

    def test_single_agent(self):
        traits = np.array([[0.5, -0.3]], dtype=np.float32)
        metrics = trait_specialization_metrics(traits)
        assert metrics["mean_pairwise_trait_distance"] == 0.0

    def test_zero_trait_dim(self):
        traits = np.zeros((5, 1), dtype=np.float32)
        metrics = trait_specialization_metrics(traits)
        assert metrics["trait_variance"] == 0.0


class TestBehavioralSpecializationMetrics:
    """Behavioral specialization metric tests."""

    def test_no_specialization(self):
        # All agents produce equal A and B
        prod_A = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        prod_B = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        metrics = behavioral_specialization_metrics(prod_A, prod_B)
        assert np.allclose(metrics["specialization_mean"], 0.0)

    def test_complete_specialization(self):
        # Some produce only A, some only B
        prod_A = np.array([10.0, 0.0, 5.0], dtype=np.float32)
        prod_B = np.array([0.0, 10.0, 5.0], dtype=np.float32)
        metrics = behavioral_specialization_metrics(prod_A, prod_B)
        # Agents 0 and 1 are fully specialized (idx=1.0), agent 2 is balanced (idx=0.0)
        # Mean = (1.0 + 1.0 + 0.0) / 3 ≈ 0.667
        assert metrics["specialization_mean"] > 0.5

    def test_zero_production(self):
        prod_A = np.zeros(3, dtype=np.float32)
        prod_B = np.zeros(3, dtype=np.float32)
        metrics = behavioral_specialization_metrics(prod_A, prod_B)
        # All zeros → division by zero → should not crash
        assert metrics["specialization_mean"] >= 0.0


class TestRoleClustering:
    """Role clustering tests."""

    def test_clustering_basic(self):
        share_A = np.array([0.9, 0.1, 0.5, 0.85, 0.15], dtype=np.float32)
        wealth = np.array([1.0, 1.0, 0.5, 0.8, 1.2], dtype=np.float32)
        survival = np.array([50, 50, 30, 45, 50], dtype=np.float32)

        metrics = role_clustering_metrics(share_A, wealth, survival, n_clusters=2)
        assert "role_counts" in metrics
        assert sum(metrics["role_counts"].values()) == 5


class TestWelfareMetrics:
    """Welfare/productivity metric tests."""

    def test_basic_computation(self):
        wealth = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        alive = np.array([True, True, True, False, False])

        metrics = welfare_productivity_metrics(
            total_output_A=10.0,
            total_output_B=8.0,
            survival_rate=0.6,
            mean_lifetime=40.0,
            final_wealth=wealth,
            alive=alive,
        )

        assert metrics["total_output"] == 18.0
        assert metrics["survival_rate"] == 0.6
        assert metrics["gini_coefficient"] > 0.0
        assert metrics["final_wealth_mean"] == 3.0
        assert "final_wealth_median" in metrics


class TestComputeAllMetrics:
    """Integration test for compute_all_metrics."""

    def test_returns_all_keys(self):
        traits = np.array([[0.5, -0.5], [-0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
        prod_A = np.array([10.0, 2.0, 5.0], dtype=np.float32)
        prod_B = np.array([2.0, 10.0, 5.0], dtype=np.float32)
        wealth = np.array([1.5, 1.2, 1.0], dtype=np.float32)
        survival = np.array([50, 50, 30], dtype=np.float32)
        alive = np.array([True, True, False])

        metrics = compute_all_metrics(
            traits, prod_A, prod_B, wealth, survival, alive,
            total_output_A=17.0, total_output_B=17.0,
        )

        required = [
            "trait_variance", "trait_bimodality_proxy", "mean_pairwise_trait_distance",
            "specialization_mean", "specialization_max",
            "total_output", "survival_rate", "gini_coefficient",
        ]
        for key in required:
            assert key in metrics, f"Missing key: {key}"


class TestInequalityMetrics:
    """Inequality metrics tests."""

    def test_gini_match(self):
        values = np.array([1.0, 2.0, 3.0, 4.0])
        assert gini_coefficient(values) == gini2(values)

    def test_theil_equal(self):
        values = np.array([1.0, 1.0, 1.0])
        assert theil_index(values) == 0.0

    def test_wealth_percentiles(self):
        wealth = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        p = wealth_percentiles(wealth)
        assert p["p50"] == 3.0
        assert p["p25"] == 2.0
        assert p["p75"] == 4.0

    def test_concentration_ratio(self):
        values = np.array([1.0, 1.0, 1.0, 10.0])
        cr = concentration_ratio(values, top_k=1)
        # Top 1 holds 10/13 ≈ 0.769
        assert cr > 0.7
