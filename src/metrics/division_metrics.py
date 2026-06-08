"""Division of labor metrics — specialization, clustering, productivity.

Pure NumPy implementation. No interpretation — just compute and return numbers.
"""

from __future__ import annotations

import numpy as np
from typing import Any


def trait_specialization_metrics(traits: np.ndarray) -> dict:
    """Compute trait-level specialization metrics.

    Args:
        traits: (n_agents, trait_dim) trait vectors

    Returns:
        dict with: trait_variance, trait_bimodality_proxy, mean_pairwise_trait_distance
    """
    n_agents, trait_dim = traits.shape

    if trait_dim == 0 or n_agents <= 1:
        return {
            "trait_variance": 0.0,
            "trait_bimodality_proxy": 0.0,
            "mean_pairwise_trait_distance": 0.0,
        }

    # Per-dimension variance, averaged
    trait_variance = float(np.var(traits, axis=0).mean())

    # Bimodality proxy: kurtosis > 0 → more peaked (unimodal), kurtosis < 0 → more bimodal
    # We invert and normalize to [0, 1] where higher = more bimodal
    from scipy.stats import kurtosis as scipy_kurtosis
    try:
        kurt_vals = [scipy_kurtosis(traits[:, d]) for d in range(trait_dim)]
        kurt_mean = np.mean(kurt_vals)
        # Map: kurtosis ≈ -1.2 (bimodal) → ~1.0, kurtosis ≈ 0 (normal) → ~0.5, kurtosis ≈ large → ~0
        bimodality = float(np.clip(1.0 - (kurt_mean + 1.2) / 3.0, 0.0, 1.0))
    except Exception:
        bimodality = 0.0

    # Mean pairwise distance
    if n_agents > 1:
        from scipy.spatial.distance import pdist
        dist = pdist(traits).mean()
    else:
        dist = 0.0

    return {
        "trait_variance": trait_variance,
        "trait_bimodality_proxy": bimodality,
        "mean_pairwise_trait_distance": float(dist),
    }


def behavioral_specialization_metrics(
    production_A: np.ndarray,
    production_B: np.ndarray,
) -> dict:
    """Compute behavioral specialization metrics.

    Args:
        production_A: (n_agents,) total production of good A per agent
        production_B: (n_agents,) total production of good B per agent

    Returns:
        dict with specialization indices per agent and population mean
    """
    total_production = production_A + production_B
    # Avoid division by zero
    mask = total_production > 0
    n_agents = len(production_A)

    # Production share of A
    production_share_A = np.zeros(n_agents, dtype=np.float32)
    production_share_A[mask] = production_A[mask] / total_production[mask]

    # Specialization index: abs(share_A - 0.5) * 2 ∈ [0, 1]
    specialization_index = np.abs(production_share_A - 0.5) * 2.0

    return {
        "production_share_A": production_share_A.tolist(),
        "production_share_A_mean": float(np.mean(production_share_A)),
        "production_share_A_std": float(np.std(production_share_A)),
        "specialization_index": specialization_index.tolist(),
        "specialization_mean": float(np.mean(specialization_index)),
        "specialization_std": float(np.std(specialization_index)),
        "specialization_max": float(np.max(specialization_index)),
    }


def role_clustering_metrics(
    production_share_A: np.ndarray,
    wealth: np.ndarray,
    survival_steps: np.ndarray,
    n_clusters: int = 3,
    seed: int = 42,
) -> dict:
    """Simple KMeans-based role clustering.

    Uses production_share_A, wealth, survival_steps as features.

    Args:
        production_share_A: (n_agents,) share of A in total production
        wealth: (n_agents,) final wealth
        survival_steps: (n_agents,) survival steps
        n_clusters: Number of role clusters
        seed: Random seed for KMeans

    Returns:
        dict with role_counts and cluster centers
    """
    n_agents = len(production_share_A)
    if n_agents < n_clusters:
        return {
            "role_counts": {i: 1 for i in range(n_agents)},
            "cluster_labels": list(range(n_agents)),
            "n_clusters": n_agents,
        }

    try:
        from sklearn.cluster import KMeans

        features = np.stack([
            production_share_A,
            wealth / max(np.max(wealth), 1.0),
            survival_steps / max(np.max(survival_steps), 1.0),
        ], axis=1)

        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(features)

        role_counts = {}
        for label in labels:
            role_counts[int(label)] = role_counts.get(int(label), 0) + 1

        return {
            "role_counts": role_counts,
            "cluster_labels": labels.tolist(),
            "n_clusters": n_clusters,
        }
    except ImportError:
        # Fallback: simple threshold-based classification
        labels = np.zeros(n_agents, dtype=np.int32)
        labels[production_share_A > 0.6] = 1  # A-specialist
        labels[(production_share_A > 0.4) & (production_share_A <= 0.6)] = 2  # generalist
        labels[production_share_A <= 0.4] = 3  # B-specialist

        role_counts = {}
        for label in labels:
            role_counts[int(label)] = role_counts.get(int(label), 0) + 1

        return {
            "role_counts": role_counts,
            "cluster_labels": labels.tolist(),
            "n_clusters": len(role_counts),
        }


def welfare_productivity_metrics(
    total_output_A: float,
    total_output_B: float,
    survival_rate: float,
    mean_lifetime: float,
    final_wealth: np.ndarray,
    alive: np.ndarray,
) -> dict:
    """Compute welfare and productivity summary metrics.

    Args:
        total_output_A: Total production of good A across all agents
        total_output_B: Total production of good B across all agents
        survival_rate: Fraction of agents still alive at end
        mean_lifetime: Mean survival steps across agents
        final_wealth: (n_agents,) final wealth
        alive: (n_agents,) alive mask

    Returns:
        dict with welfare metrics
    """
    gini = gini_coefficient(final_wealth)

    return {
        "total_output_A": float(total_output_A),
        "total_output_B": float(total_output_B),
        "total_output": float(total_output_A + total_output_B),
        "survival_rate": float(survival_rate),
        "mean_lifetime": float(mean_lifetime),
        "final_wealth_mean": float(np.mean(final_wealth)),
        "final_wealth_std": float(np.std(final_wealth)),
        "final_wealth_median": float(np.median(final_wealth)),
        "gini_coefficient": gini,
    }


def gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini coefficient.

    Args:
        values: (n,) array of values (e.g., wealth)

    Returns:
        Gini coefficient ∈ [0, 1], where 0 = perfect equality
    """
    values = np.array(values, dtype=np.float64)
    values = np.maximum(values, 0)  # Clip negatives

    if len(values) <= 1 or np.sum(values) == 0:
        return 0.0

    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * sorted_vals)) / (n * np.sum(sorted_vals)) - (n + 1) / n
    return float(gini)


def compute_all_metrics(
    traits: np.ndarray,
    production_A: np.ndarray,
    production_B: np.ndarray,
    wealth: np.ndarray,
    survival_steps: np.ndarray,
    alive: np.ndarray,
    total_output_A: float,
    total_output_B: float,
) -> dict:
    """Compute all division of labor metrics in one call.

    Args:
        traits: (n_agents, trait_dim) traits
        production_A: (n_agents,) total A production
        production_B: (n_agents,) total B production
        wealth: (n_agents,) final wealth
        survival_steps: (n_agents,) survival steps per agent
        alive: (n_agents,) alive mask
        total_output_A: Scalar total A output
        total_output_B: Scalar total B output

    Returns:
        dict with all metrics combined
    """
    n_agents = len(wealth)
    survival_rate = float(np.mean(alive))
    mean_lifetime = float(np.mean(survival_steps))

    trait_metrics = trait_specialization_metrics(traits)
    behavior_metrics = behavioral_specialization_metrics(production_A, production_B)
    role_metrics = role_clustering_metrics(
        np.array(behavior_metrics["production_share_A"]),
        wealth,
        survival_steps,
    )
    welfare_metrics = welfare_productivity_metrics(
        total_output_A, total_output_B, survival_rate, mean_lifetime, wealth, alive,
    )

    return {
        **trait_metrics,
        **behavior_metrics,
        "role_clustering": role_metrics,
        **welfare_metrics,
    }
