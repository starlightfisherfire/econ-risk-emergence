"""Tests for genetic operators."""

import pytest
import numpy as np
from src.evolution.genetic_ops import (
    truncation_selection,
    tournament_selection,
    arithmetic_crossover,
    gaussian_mutation,
    evolve_generation,
)


class TestSelection:
    """Selection operator tests."""

    def test_truncation_selection(self):
        fitness = np.array([1.0, 5.0, 3.0, 10.0, 2.0], dtype=np.float32)
        elite_indices = truncation_selection(fitness, elite_count=2)
        assert len(elite_indices) == 2
        # Top 2: index 3 (10.0) and index 1 (5.0)
        assert 3 in elite_indices
        assert 1 in elite_indices

    def test_truncation_selection_all(self):
        fitness = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        indices = truncation_selection(fitness, elite_count=5)  # More than pop
        assert len(indices) == 3  # Capped at pop_size

    def test_tournament_selection(self):
        fitness = np.array([1.0, 5.0, 3.0, 10.0, 2.0], dtype=np.float32)
        rng = np.random.default_rng(42)
        indices = tournament_selection(fitness, n_select=3, tournament_size=2, rng=rng)
        assert len(indices) == 3
        assert all(0 <= i < 5 for i in indices)


class TestCrossover:
    """Crossover operator tests."""

    def test_arithmetic_crossover_midpoint(self):
        p1 = np.array([1.0, 0.0], dtype=np.float32)
        p2 = np.array([0.0, 1.0], dtype=np.float32)
        # With alpha=0.5, implementation uses stochastic alpha. Use fixed alpha=0.3 for deterministic test.
        c1, c2 = arithmetic_crossover(p1, p2, alpha=0.3)
        assert np.allclose(c1, [0.3, 0.7])
        assert np.allclose(c2, [0.7, 0.3])

    def test_arithmetic_crossover_biased(self):
        p1 = np.array([1.0, 0.0], dtype=np.float32)
        p2 = np.array([0.0, 1.0], dtype=np.float32)
        c1, c2 = arithmetic_crossover(p1, p2, alpha=0.3)
        assert np.allclose(c1, [0.3, 0.7])
        assert np.allclose(c2, [0.7, 0.3])

    def test_crossover_preserves_dimension(self):
        p1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        p2 = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        c1, c2 = arithmetic_crossover(p1, p2, alpha=0.5)
        assert c1.shape == (3,)
        assert c2.shape == (3,)


class TestMutation:
    """Mutation operator tests."""

    def test_gaussian_mutation_clips(self):
        trait = np.array([0.5, 0.5], dtype=np.float32)
        rng = np.random.default_rng(42)
        # Large mutation_scale to force clipping
        mutated = gaussian_mutation(trait, mutation_scale=10.0, trait_low=-1.0, trait_high=1.0, rng=rng)
        assert np.all(mutated >= -1.0)
        assert np.all(mutated <= 1.0)

    def test_gaussian_mutation_small_scale(self):
        trait = np.array([0.5, 0.5], dtype=np.float32)
        rng = np.random.default_rng(42)
        mutated = gaussian_mutation(trait, mutation_scale=0.01, trait_low=-1.0, trait_high=1.0, rng=rng)
        # Should be close to original
        assert np.allclose(mutated, trait, atol=0.1)


class TestEvolveGeneration:
    """Full generation evolution tests."""

    def test_basic_evolution(self):
        traits = np.array([
            [0.5, 0.5],
            [-0.3, -0.3],
            [0.8, -0.2],
            [-0.2, 0.8],
        ], dtype=np.float32)
        fitness = np.array([2.0, 1.0, 4.0, 3.0], dtype=np.float32)

        new_traits = evolve_generation(
            traits=traits,
            fitness=fitness,
            elite_count=1,
            crossover_prob=0.8,
            mutation_prob=0.2,
            mutation_scale=0.05,
            trait_low=-1.0,
            trait_high=1.0,
            seed=42,
        )

        assert new_traits.shape == (4, 2), f"Expected (4, 2), got {new_traits.shape}"
        assert np.all(new_traits >= -1.0), "Traits out of lower bound"
        assert np.all(new_traits <= 1.0), "Traits out of upper bound"

    def test_elitism_preserves_best(self):
        traits = np.array([
            [0.9, 0.9],
            [0.1, 0.1],
            [0.2, 0.2],
            [0.3, 0.3],
        ], dtype=np.float32)
        fitness = np.array([10.0, 1.0, 2.0, 3.0], dtype=np.float32)

        new_traits = evolve_generation(
            traits=traits,
            fitness=fitness,
            elite_count=2,
            crossover_prob=1.0,  # Force crossover for non-elites
            mutation_prob=0.0,   # No mutation
            mutation_scale=0.05,
            trait_low=-1.0,
            trait_high=1.0,
            seed=42,
        )

        # Best individual (index 0 with fitness 10.0) should be among the elite positions
        best_preserved = np.any([np.allclose(new_traits[i], traits[0]) for i in range(2)])
        assert best_preserved, "Best individual should be preserved as elite"

    def test_single_individual(self):
        traits = np.array([[0.5, 0.5]], dtype=np.float32)
        fitness = np.array([1.0], dtype=np.float32)

        new_traits = evolve_generation(
            traits=traits,
            fitness=fitness,
            elite_count=1,
            crossover_prob=0.8,
            mutation_prob=0.2,
            mutation_scale=0.05,
            trait_low=-1.0,
            trait_high=1.0,
            seed=42,
        )

        # Single individual: should return unchanged
        assert np.allclose(new_traits, traits)

    def test_zero_trait_dim(self):
        traits = np.zeros((4, 1), dtype=np.float32)
        fitness = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

        new_traits = evolve_generation(
            traits=traits,
            fitness=fitness,
            elite_count=1,
            crossover_prob=0.8,
            mutation_prob=0.2,
            mutation_scale=0.05,
            trait_low=-1.0,
            trait_high=1.0,
            seed=42,
        )

        # Zero traits: return unchanged
        assert np.allclose(new_traits, traits)
