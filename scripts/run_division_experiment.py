#!/usr/bin/env python3
"""Run Division of Labor experiment.

Supports multiple configs (base, ablation variants) and optional PPO mode.

Usage:
    python scripts/run_division_experiment.py --config configs/division_of_labor/base.yaml
    python scripts/run_division_experiment.py --config configs/division_of_labor/ablation_no_trait.yaml
"""

from __future__ import annotations

import sys
import json
import csv
import time
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml, deep_update
from src.evolution.evolutionary_loop import run_evolutionary_loop
from src.evolution.trait_population import TraitPopulation
from src.metrics.division_metrics import compute_all_metrics
from src.analysis.analyze_division_results import print_summary


def main():
    parser = argparse.ArgumentParser(description="Run Division of Labor Experiment")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to experiment config YAML")
    parser.add_argument("--ppo", action="store_true",
                        help="Enable PPO training (default: random/scripted policy)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override random seed")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (auto-generated if not specified)")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        print(f"ERROR: Config not found: {config_path}")
        sys.exit(1)

    config = load_yaml(str(config_path))

    if args.seed is not None:
        config["seed"] = args.seed
    if args.ppo:
        config.setdefault("ppo", {})["enabled"] = True

    env_cfg = config.get("env", {})
    ga_cfg = config.get("ga", {})
    n_agents = int(env_cfg.get("n_agents", 16))
    n_generations = int(ga_cfg.get("n_generations", 50))
    trait_dim = int(env_cfg.get("trait_dim", 2))

    print("=" * 70)
    print("Division of Labor — Experiment")
    print(f"Config: {args.config}")
    print(f"n_agents={n_agents}, trait_dim={trait_dim}, generations={n_generations}")
    print(f"PPO: {'enabled' if args.ppo else 'disabled'}")
    print(f"Switch cost: {env_cfg.get('switch_cost', 'N/A')}")
    print(f"Reward mode: {env_cfg.get('reward_mode', 'N/A')}")
    print("=" * 70)

    # Output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        config_name = Path(args.config).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "runs" / f"division_{config_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run evolutionary loop
    t_start = time.time()
    results = run_evolutionary_loop(config, verbose=True)
    t_elapsed = time.time() - t_start

    # ============================================================
    # Save outputs
    # ============================================================

    # config.yaml (snapshot)
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # metrics.json
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # population_summary.csv
    final_traits = np.array(results.get("final_traits", []))
    final_fitness = np.array(results.get("final_fitness", []))

    with open(output_dir / "population_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        header = ["agent_id", "generation"]
        for d in range(max(trait_dim, 1)):
            header.append(f"trait_{d}")
        header += ["fitness", "skill_A", "skill_B"]
        writer.writerow(header)

        if len(final_traits) > 0:
            pop = TraitPopulation(
                population_size=len(final_traits),
                trait_dim=trait_dim,
                seed=config.get("seed", 42),
            )
            pop.traits = final_traits
            skill_A, skill_B = pop.compute_skills()

            for i in range(len(final_traits)):
                row = [i, n_generations - 1]
                if trait_dim > 0:
                    row += list(final_traits[i])
                else:
                    row += [0.0]
                row += [float(final_fitness[i]) if i < len(final_fitness) else 0.0,
                        float(skill_A[i]), float(skill_B[i])]
                writer.writerow(row)

    # README
    readme = f"""# Division of Labor Experiment

## Configuration
- Config: {args.config}
- n_agents: {n_agents}
- trait_dim: {trait_dim}
- generations: {n_generations}
- PPO: {'enabled' if args.ppo else 'disabled'}
- Reward mode: {env_cfg.get('reward_mode', 'N/A')}
- Switch cost: {env_cfg.get('switch_cost', 'N/A')}

## Timing
- Elapsed: {t_elapsed:.1f}s
- Generations: {len(results.get('generations', []))}

## Quick Summary
```
"""
    gen_list = results.get("generations", [])
    if gen_list:
        last = gen_list[-1]
        readme += f"Final generation: {last.get('generation', '?')}\n"
        readme += f"Mean fitness: {last.get('mean_fitness', 0):.2f}\n"
        readme += f"Max fitness: {last.get('max_fitness', 0):.2f}\n"
        readme += f"Survival mean: {last.get('survival_steps_mean', 0):.1f}\n"
        readme += f"Trait variance: {last.get('trait_variance', 0):.4f}\n"
    readme += "```\n"
    readme += f"\n## Reproduce\n```bash\npython scripts/run_division_experiment.py --config {args.config}\n```\n"

    with open(output_dir / "README_run.md", "w") as f:
        f.write(readme)

    # ============================================================
    # Print summary
    # ============================================================
    print(f"\nOutput written to: {output_dir}")
    print(f"Elapsed: {t_elapsed:.1f}s")
    print(f"Generations: {len(gen_list)}")

    if gen_list:
        print_summary(str(output_dir))


if __name__ == "__main__":
    main()
