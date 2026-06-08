"""Genetic operators for trait evolution.

Supports:
- Truncation selection
- Elitism
- Arithmetic crossover
- Gaussian mutation
- Mutation clipping to trait bounds
"""

from __future__ import annotations

import numpy as np


def truncation_selection(
    fitness: np.ndarray,
    elite_count: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Select top-k individuals by fitness.

    Args:
        fitness: (pop_size,) fitness values
        elite_count: Number of elites to keep
        rng: Not used (deterministic selection)

    Returns:
        indices: (elite_count,) indices of selected individuals
    """
    pop_size = len(fitness)
    elite_count = min(elite_count, pop_size)
    return np.argsort(fitness)[-elite_count:]


def tournament_selection(
    fitness: np.ndarray,
    n_select: int,
    tournament_size: int = 3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Tournament selection: pick n_select individuals.

    Args:
        fitness: (pop_size,) fitness values
        n_select: Number of individuals to select
        tournament_size: Number of individuals per tournament
        rng: Random generator

    Returns:
        indices: (n_select,) indices of selected individuals
    """
    if rng is None:
        rng = np.random.default_rng(42)

    pop_size = len(fitness)
    indices = np.zeros(n_select, dtype=np.int32)

    for i in range(n_select):
        candidates = rng.choice(pop_size, size=tournament_size, replace=False)
        winner = candidates[np.argmax(fitness[candidates])]
        indices[i] = winner

    return indices


def arithmetic_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    alpha: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Arithmetic crossover: child = alpha * p1 + (1-alpha) * p2.

    Args:
        parent1: (trait_dim,) trait vector
        parent2: (trait_dim,) trait vector
        alpha: Mixing coefficient ∈ [0, 1]
        rng: Random generator (for stochastic alpha)

    Returns:
        child1, child2: Two child trait vectors
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Stochastic alpha if alpha=0.5 (default uniform)
    if alpha == 0.5:
        alpha = rng.uniform(0.3, 0.7)

    child1 = alpha * parent1 + (1.0 - alpha) * parent2
    child2 = (1.0 - alpha) * parent1 + alpha * parent2

    return child1.astype(np.float32), child2.astype(np.float32)


def gaussian_mutation(
    trait: np.ndarray,
    mutation_scale: float = 0.05,
    trait_low: float = -1.0,
    trait_high: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply Gaussian mutation with clipping to bounds.

    Args:
        trait: (trait_dim,) trait vector
        mutation_scale: Std dev of Gaussian noise
        trait_low: Lower bound
        trait_high: Upper bound
        rng: Random generator

    Returns:
        mutated: (trait_dim,) mutated trait vector
    """
    if rng is None:
        rng = np.random.default_rng(42)

    noise = rng.normal(0.0, mutation_scale, size=trait.shape)
    mutated = trait + noise
    mutated = np.clip(mutated, trait_low, trait_high)
    return mutated.astype(np.float32)


def evolve_generation(
    traits: np.ndarray,
    fitness: np.ndarray,
    elite_count: int = 2,
    crossover_prob: float = 0.8,
    mutation_prob: float = 0.2,
    mutation_scale: float = 0.05,
    trait_low: float = -1.0,
    trait_high: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    """Perform one generation of GA evolution.

    Steps:
    1. Elitism: keep top elite_count individuals unchanged
    2. Selection: tournament select parents for remaining slots
    3. Crossover: arithmetic crossover with probability crossover_prob
    4. Mutation: Gaussian mutation with probability mutation_prob

    Args:
        traits: (pop_size, trait_dim) current trait population
        fitness: (pop_size,) fitness values (higher is better)
        elite_count: Number of elite individuals to preserve
        crossover_prob: Probability of crossover per child pair
        mutation_prob: Probability of mutation per child
        mutation_scale: Std dev of Gaussian mutation noise
        trait_low: Lower bound for traits
        trait_high: Upper bound for traits
        seed: Random seed

    Returns:
        new_traits: (pop_size, trait_dim) next generation traits
    """
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    pop_size, trait_dim = traits.shape

    if pop_size <= 1 or trait_dim == 0:
        return traits.copy()

    new_traits = np.zeros_like(traits)

    # 1. Elitism: preserve top-k
    n_elite = min(elite_count, pop_size)
    elite_indices = truncation_selection(fitness, n_elite)
    new_traits[:n_elite] = traits[elite_indices]

    # 2. Fill remaining slots via tournament selection + crossover
    idx = n_elite
    while idx < pop_size:
        # Select two parents
        parent_idx = tournament_selection(fitness, 2, tournament_size=3, rng=rng)
        p1 = traits[parent_idx[0]]
        p2 = traits[parent_idx[1]]

        if rng.random() < crossover_prob:
            c1, c2 = arithmetic_crossover(p1, p2, rng=rng)
        else:
            c1, c2 = p1.copy(), p2.copy()

        # Mutation
        if rng.random() < mutation_prob:
            c1 = gaussian_mutation(c1, mutation_scale, trait_low, trait_high, rng=rng)
        if rng.random() < mutation_prob:
            c2 = gaussian_mutation(c2, mutation_scale, trait_low, trait_high, rng=rng)

        # Place children
        if idx < pop_size:
            new_traits[idx] = c1
            idx += 1
        if idx < pop_size:
            new_traits[idx] = c2
            idx += 1

    return new_traits
