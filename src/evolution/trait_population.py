"""Trait population — container for trait vectors in the GA outer loop.

Manages a population of trait vectors z_i ∈ R^{trait_dim}.
Provides accessors for trait stats, skill computation, and fitness assignment.
"""

from __future__ import annotations

import numpy as np


class TraitPopulation:
    """Population of trait vectors for multi-agent evolution.

    Traits are z_i ∈ [trait_low, trait_high]^{trait_dim}.
    Skills are computed from traits via linear mapping.
    Fitness is assigned externally after evaluation.
    """

    def __init__(
        self,
        population_size: int,
        trait_dim: int,
        trait_bounds: tuple[float, float] = (-1.0, 1.0),
        skill_direction_A: np.ndarray | None = None,
        skill_direction_B: np.ndarray | None = None,
        skill_baseline: float = 0.2,
        skill_scale: float = 0.5,
        seed: int = 42,
    ):
        self.population_size = population_size
        self.trait_dim = trait_dim
        self.trait_low, self.trait_high = trait_bounds
        self.skill_baseline = skill_baseline
        self.skill_scale = skill_scale
        self.rng = np.random.default_rng(seed)

        if skill_direction_A is not None:
            self.skill_direction_A = np.array(skill_direction_A, dtype=np.float32)
        else:
            self.skill_direction_A = np.array([1.0, 0.0] + [0.0] * max(trait_dim - 2, 0), dtype=np.float32)

        if skill_direction_B is not None:
            self.skill_direction_B = np.array(skill_direction_B, dtype=np.float32)
        else:
            self.skill_direction_B = np.array([0.0, 1.0] + [0.0] * max(trait_dim - 2, 0), dtype=np.float32)

        # Initialize uniform random traits
        self.traits = self.rng.uniform(
            self.trait_low, self.trait_high,
            size=(population_size, trait_dim),
        ).astype(np.float32)

        self.fitness = np.zeros(population_size, dtype=np.float32)
        self.generation = 0

    def compute_skills(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute skill_A and skill_B for all individuals.

        Returns:
            skill_A: (population_size,) array
            skill_B: (population_size,) array
        """
        if self.trait_dim == 0:
            skill_A = np.full(self.population_size, self.skill_baseline, dtype=np.float32)
            skill_B = np.full(self.population_size, self.skill_baseline, dtype=np.float32)
        else:
            dir_A = self.skill_direction_A[:self.trait_dim]
            dir_B = self.skill_direction_B[:self.trait_dim]
            skill_A = (
                self.skill_baseline
                + self.skill_scale * np.clip(np.dot(self.traits, dir_A), -1.0, 1.0)
            ).astype(np.float32)
            skill_B = (
                self.skill_baseline
                + self.skill_scale * np.clip(np.dot(self.traits, dir_B), -1.0, 1.0)
            ).astype(np.float32)
        return skill_A, skill_B

    def get_traits(self) -> np.ndarray:
        """Return a copy of current traits."""
        return self.traits.copy()

    def set_fitness(self, fitness: np.ndarray):
        """Assign fitness values after evaluation."""
        assert fitness.shape == (self.population_size,), f"Expected ({self.population_size},), got {fitness.shape}"
        self.fitness = np.array(fitness, dtype=np.float32)

    def trait_stats(self) -> dict:
        """Compute trait population statistics."""
        if self.trait_dim == 0:
            return {
                "trait_variance": 0.0,
                "trait_mean": np.array([], dtype=np.float32),
                "trait_std": np.array([], dtype=np.float32),
                "pairwise_distance": 0.0,
                "generation": self.generation,
                "mean_fitness": 0.0,
                "max_fitness": 0.0,
            }

        # Trait variance (across population, per dimension)
        trait_var = np.var(self.traits, axis=0).mean()  # scalar summary

        # Mean pairwise distance
        if self.population_size > 1:
            from scipy.spatial.distance import pdist
            pairwise_dist = pdist(self.traits).mean()
        else:
            pairwise_dist = 0.0

        return {
            "trait_variance": float(trait_var),
            "trait_mean": self.traits.mean(axis=0),
            "trait_std": self.traits.std(axis=0),
            "pairwise_distance": float(pairwise_dist),
            "generation": self.generation,
            "mean_fitness": float(np.mean(self.fitness)),
            "max_fitness": float(np.max(self.fitness)),
        }
