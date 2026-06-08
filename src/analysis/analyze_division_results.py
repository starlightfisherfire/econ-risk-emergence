"""Analyze division of labor experiment results.

Reads a runs/division_* directory and generates summary metrics + plots.
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path


def load_results(run_dir: str) -> dict:
    """Load results from a division experiment run directory.

    Args:
        run_dir: Path to run directory (e.g., runs/division_smoke_20260521_120000)

    Returns:
        dict with: metrics, config, population_summary
    """
    run_path = Path(run_dir)

    metrics_path = run_path / "metrics.json"
    config_path = run_path / "config.yaml"
    pop_path = run_path / "population_summary.csv"

    results = {}

    if metrics_path.exists():
        with open(metrics_path) as f:
            results["metrics"] = json.load(f)

    if pop_path.exists():
        import csv
        with open(pop_path) as f:
            reader = csv.DictReader(f)
            results["population"] = list(reader)

    return results


def summarize_ablation_results(run_dirs: list[str]) -> dict:
    """Compare ablation run results.

    Args:
        run_dirs: List of paths to run directories for different ablations

    Returns:
        dict with comparison table
    """
    comparison = {}
    for run_dir in run_dirs:
        name = Path(run_dir).name
        results = load_results(run_dir)
        metrics = results.get("metrics", {})

        gen_list = metrics.get("generations", [])
        last_gen = gen_list[-1] if gen_list else {}

        comparison[name] = {
            "survival_rate": last_gen.get("survival_rate", 0),
            "specialization_mean": last_gen.get("specialization_mean", 0),
            "trait_variance": last_gen.get("trait_variance", 0),
            "gini_coefficient": last_gen.get("gini_coefficient", 0),
            "total_output": last_gen.get("total_output", 0),
        }

    return comparison


def print_summary(run_dir: str):
    """Print human-readable summary of a run."""
    results = load_results(run_dir)
    metrics = results.get("metrics", {})

    print(f"Summary for {run_dir}")
    print("=" * 60)

    gen_list = metrics.get("generations", [])
    if gen_list:
        last_gen = gen_list[-1]
        print(f"Generations: {len(gen_list)}")
        print(f"Survival rate: {last_gen.get('survival_rate', 0):.3f}")
        print(f"Specialization mean: {last_gen.get('specialization_mean', 0):.3f}")
        print(f"Gini coefficient: {last_gen.get('gini_coefficient', 0):.3f}")
        print(f"Total output: {last_gen.get('total_output', 0):.2f}")

        # Show trend
        if len(gen_list) > 1:
            first = gen_list[0]
            print(f"\nTrends:")
            spec_delta = last_gen.get("specialization_mean", 0) - first.get("specialization_mean", 0)
            trait_delta = last_gen.get("trait_variance", 0) - first.get("trait_variance", 0)
            print(f"  Specialization: {first.get('specialization_mean', 0):.3f} → {last_gen.get('specialization_mean', 0):.3f} (Δ={spec_delta:+.3f})")
            print(f"  Trait variance: {first.get('trait_variance', 0):.3f} → {last_gen.get('trait_variance', 0):.3f} (Δ={trait_delta:+.3f})")

    role_clusters = metrics.get("role_clustering", {})
    if role_clusters:
        print(f"\nRole clusters: {role_clusters.get('role_counts', {})}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print_summary(sys.argv[1])
    else:
        print("Usage: python src/analysis/analyze_division_results.py <run_dir>")
