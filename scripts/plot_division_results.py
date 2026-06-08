#!/usr/bin/env python3
"""Plot division of labor experiment results.

Reads metrics from a run directory and generates:
- Trait distribution over generations
- Specialization index over generations
- Gini coefficient over generations
- Survival rate over generations

Usage:
    python scripts/plot_division_results.py runs/division_smoke_TIMESTAMP/
    python scripts/plot_division_results.py runs/division_smoke_TIMESTAMP/ --output figures/
"""

from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def plot_trait_evolution(generations: list, output_path: Path):
    """Plot trait variance and pairwise distance over generations."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping trait plot")
        return

    gens = [g["generation"] for g in generations]
    trait_var = [g.get("trait_variance", 0) for g in generations]
    pairwise_dist = [g.get("pairwise_distance", 0) for g in generations]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(gens, trait_var, "b-", linewidth=2)
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Trait Variance")
    axes[0].set_title("Trait Diversity Over Time")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(gens, pairwise_dist, "r-", linewidth=2)
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Mean Pairwise Distance")
    axes[1].set_title("Trait Dispersion Over Time")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_specialization(generations: list, output_path: Path):
    """Plot specialization metrics."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping specialization plot")
        return

    gens = [g["generation"] for g in generations]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # If generations contain specialization metrics
    if "specialization_mean" in generations[0]:
        spec_mean = [g.get("specialization_mean", 0) for g in generations]
        axes[0].plot(gens, spec_mean, "g-", linewidth=2)
        axes[0].set_ylabel("Specialization Mean")
    else:
        axes[0].text(0.5, 0.5, "No specialization data", ha="center")

    axes[0].set_xlabel("Generation")
    axes[0].set_title("Behavioral Specialization Over Time")
    axes[0].grid(True, alpha=0.3)

    if "gini_coefficient" in generations[0]:
        gini = [g.get("gini_coefficient", 0) for g in generations]
        axes[1].plot(gens, gini, "orange", linewidth=2)
        axes[1].set_ylabel("Gini Coefficient")
    else:
        axes[1].text(0.5, 0.5, "No Gini data", ha="center")

    axes[1].set_xlabel("Generation")
    axes[1].set_title("Inequality Over Time")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_fitness(generations: list, output_path: Path):
    """Plot fitness evolution."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping fitness plot")
        return

    gens = [g["generation"] for g in generations]
    mean_fit = [g.get("mean_fitness", 0) for g in generations]
    max_fit = [g.get("max_fitness", 0) for g in generations]
    survival = [g.get("survival_steps_mean", 0) for g in generations]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(gens, mean_fit, "b-", label="Mean", linewidth=2)
    axes[0].plot(gens, max_fit, "r--", label="Max", linewidth=1.5)
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Fitness")
    axes[0].set_title("Fitness Evolution")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(gens, survival, "g-", linewidth=2)
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Mean Survival Steps")
    axes[1].set_title("Survival Over Generations")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Division of Labor Results")
    parser.add_argument("run_dir", type=str, help="Path to experiment run directory")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for figures (default: run_dir/figures/)")
    args = parser.parse_args()

    run_path = Path(args.run_dir)
    if not run_path.exists():
        print(f"ERROR: Run directory not found: {run_path}")
        sys.exit(1)

    metrics_file = run_path / "metrics.json"
    if not metrics_file.exists():
        print(f"ERROR: metrics.json not found in {run_path}")
        sys.exit(1)

    with open(metrics_file) as f:
        metrics = json.load(f)

    generations = metrics.get("generations", [])
    if not generations:
        print("No generation data found.")
        sys.exit(1)

    print(f"Plotting {len(generations)} generations from {run_path}")

    output_dir = Path(args.output) if args.output else run_path / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_trait_evolution(generations, output_dir / "trait_evolution.png")
    plot_specialization(generations, output_dir / "specialization.png")
    plot_fitness(generations, output_dir / "fitness_evolution.png")

    print(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
