"""Tests for TraitPopulation."""

import pytest
import numpy as np
from src.evolution.trait_population import TraitPopulation


class TestTraitPopulation:
    """Core trait population tests."""

    def test_initialization(self):
        pop = TraitPopulation(population_size=10, trait_dim=2, seed=42)
        assert pop.traits.shape == (10, 2)
        assert np.all(pop.traits >= -1.0)
        assert np.all(pop.traits <= 1.0)
        assert pop.generation == 0

    def test_compute_skills(self):
        pop = TraitPopulation(population_size=4, trait_dim=2, seed=42)
        pop.traits = np.array([
            [1.0, -1.0],   # High A, low B
            [-1.0, 1.0],   # Low A, high B
            [0.0, 0.0],    # Neutral
            [0.5, 0.5],    # Both positive
        ], dtype=np.float32)

        skill_A, skill_B = pop.compute_skills()
        assert skill_A.shape == (4,)
        assert skill_B.shape == (4,)

        # High trait[0] → high skill_A
        assert skill_A[0] > skill_A[1], "Agent with high trait[0] should have higher skill_A"
        # High trait[1] → high skill_B
        assert skill_B[1] > skill_B[0], "Agent with high trait[1] should have higher skill_B"
        # Neutral agent
        assert abs(skill_A[2] - 0.2) < 0.01, f"Neutral skill_A should be ~0.2, got {skill_A[2]}"

    def test_fitness_assignment(self):
        pop = TraitPopulation(population_size=5, trait_dim=2, seed=42)
        fitness = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        pop.set_fitness(fitness)
        assert np.allclose(pop.fitness, fitness)

    def test_fitness_shape_error(self):
        pop = TraitPopulation(population_size=5, trait_dim=2, seed=42)
        with pytest.raises(AssertionError):
            pop.set_fitness(np.array([1.0, 2.0]))  # Wrong shape

    def test_trait_stats(self):
        pop = TraitPopulation(population_size=10, trait_dim=2, seed=42)
        fitness = np.arange(10, dtype=np.float32)
        pop.set_fitness(fitness)

        stats = pop.trait_stats()
        assert "trait_variance" in stats
        assert "pairwise_distance" in stats
        assert "mean_fitness" in stats
        assert "max_fitness" in stats
        assert stats["generation"] == 0
        assert stats["mean_fitness"] > 0
        assert stats["max_fitness"] == 9.0

    def test_zero_trait_dim(self):
        pop = TraitPopulation(population_size=5, trait_dim=0, seed=42)
        assert pop.traits.shape[0] == 5, f"Expected 5 individuals, got {pop.traits.shape[0]}"

        skill_A, skill_B = pop.compute_skills()
        assert np.allclose(skill_A, pop.skill_baseline)
        assert np.allclose(skill_B, pop.skill_baseline)

        stats = pop.trait_stats()
        assert stats["trait_variance"] == 0.0

    def test_get_traits_returns_copy(self):
        pop = TraitPopulation(population_size=5, trait_dim=2, seed=42)
        traits1 = pop.get_traits()
        traits1[0, 0] = 999.0  # Mutate copy
        traits2 = pop.get_traits()
        assert not np.array_equal(traits1, traits2), "get_traits should return a copy"
