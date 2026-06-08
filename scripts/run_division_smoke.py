#!/usr/bin/env python3
"""Division of Labor Smoke Test.

Minimal validation run (< 1 minute on CPU) using configs/division_of_labor/smoke.yaml.
Tests: env shape, NaN/Inf, alive mask, trait freezing, GA dims, metrics computation.
"""

from __future__ import annotations

import sys
import os
import json
import csv
import time
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml, deep_update
from src.envs.division_of_labor_env import DivisionOfLaborEnv
from src.agents.conditioned_policy import RandomPolicy, TraitConditionedPolicy
from src.evolution.trait_population import TraitPopulation
from src.evolution.genetic_ops import evolve_generation
from src.evolution.evolutionary_loop import compute_fitness
from src.metrics.division_metrics import compute_all_metrics


def check_shape(obj, expected_shape, name: str) -> bool:
    """Check if array has expected shape."""
    actual = np.array(obj).shape
    ok = actual == expected_shape
    if not ok:
        print(f"  FAIL {name}: expected shape {expected_shape}, got {actual}")
    else:
        print(f"  OK   {name}: shape {actual}")
    return ok


def check_no_nan_inf(arr: np.ndarray, name: str) -> bool:
    """Check array has no NaN or Inf."""
    has_nan = np.any(np.isnan(arr))
    has_inf = np.any(np.isinf(arr))
    ok = not has_nan and not has_inf
    if not ok:
        print(f"  FAIL {name}: NaN={has_nan}, Inf={has_inf}")
    else:
        print(f"  OK   {name}: no NaN/Inf")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Division of Labor Smoke Test")
    parser.add_argument("--config", type=str, default="configs/division_of_labor/smoke.yaml",
                        help="Path to smoke config YAML")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        print(f"ERROR: Config not found: {config_path}")
        sys.exit(1)

    config = load_yaml(str(config_path))
    config["seed"] = args.seed
    env_cfg = config.get("env", {})
    ga_cfg = config.get("ga", {})

    n_agents = int(env_cfg.get("n_agents", 8))
    horizon = int(env_cfg.get("horizon", 50))
    trait_dim = int(env_cfg.get("trait_dim", 2))
    pop_size = int(ga_cfg.get("population_size", n_agents))
    n_generations = int(ga_cfg.get("n_generations", 2))

    print("=" * 60)
    print("Division of Labor — Smoke Test")
    print(f"Config: {args.config}")
    print(f"n_agents={n_agents}, horizon={horizon}, trait_dim={trait_dim}")
    print(f"generations={n_generations}")
    print("=" * 60)

    tests_passed = 0
    tests_total = 0

    # ============================================================
    # Test 1: Environment reset returns valid shapes
    # ============================================================
    print("\n--- Test 1: Environment reset shape ---")
    tests_total += 1
    env = DivisionOfLaborEnv(env_cfg)
    obs = env.reset(seed=42)
    expected_obs_dim = 4 + max(trait_dim, 1) + 2  # states + traits + step_norm + last_task
    if check_shape(obs, (n_agents, expected_obs_dim), "obs"):
        tests_passed += 1

    # ============================================================
    # Test 2: Environment step no NaN/Inf
    # ============================================================
    print("\n--- Test 2: Environment step NaN/Inf ---")
    tests_total += 1
    policy = RandomPolicy(act_dim=4, seed=42)
    alive = env.get_alive_mask()
    actions = policy.select_actions(obs, env.traits, alive)

    obs2, rewards, dones, info = env.step(actions)

    all_ok = True
    all_ok &= check_no_nan_inf(obs2, "obs after step")
    all_ok &= check_no_nan_inf(rewards, "rewards")
    if all_ok:
        tests_passed += 1

    # ============================================================
    # Test 3: Alive mask correctly updated
    # ============================================================
    print("\n--- Test 3: Alive mask update ---")
    tests_total += 1
    env2 = DivisionOfLaborEnv(env_cfg)
    env2.reset(seed=42)

    # Force one agent to have very low energy
    env2.energy[0] = -100.0

    policy2 = RandomPolicy(act_dim=4, seed=42)
    alive2 = env2.get_alive_mask()
    actions2 = policy2.select_actions(env2._get_obs(), env2.traits, alive2)
    obs_r, rewards_r, dones_r, info_r = env2.step(actions2)

    # Agent 0 should be dead after step
    agent0_dead = not env2.alive[0]
    if agent0_dead:
        print(f"  OK   Agent 0 correctly dead (energy=0)")
        tests_passed += 1
    else:
        print(f"  FAIL Agent 0 should be dead but is alive")

    # ============================================================
    # Test 4: Trait vector not modified during inner step
    # ============================================================
    print("\n--- Test 4: Trait freezing in inner step ---")
    tests_total += 1
    env3 = DivisionOfLaborEnv(env_cfg)
    obs3 = env3.reset(seed=42)
    traits_before = env3.copy_traits()

    policy3 = RandomPolicy(act_dim=4, seed=42)
    alive3 = env3.get_alive_mask()

    for _ in range(10):
        actions3 = policy3.select_actions(env3._get_obs(), env3.traits, alive3)
        obs3, _, dones3, _ = env3.step(actions3)
        alive3 = env3.get_alive_mask()
        if np.all(~alive3):
            break

    traits_after = env3.copy_traits()
    traits_equal = np.allclose(traits_before, traits_after)
    if traits_equal:
        print(f"  OK   Traits unchanged across steps")
        tests_passed += 1
    else:
        print(f"  FAIL Traits changed during steps!")
        print(f"       Before: {traits_before[:2]}")
        print(f"       After:  {traits_after[:2]}")

    # ============================================================
    # Test 5: GA operators dimension correct
    # ============================================================
    print("\n--- Test 5: GA selection/crossover/mutation dimensions ---")
    tests_total += 1
    if trait_dim > 0:
        population = TraitPopulation(
            population_size=pop_size,
            trait_dim=trait_dim,
            trait_bounds=tuple(ga_cfg.get("trait_bounds", [-1.0, 1.0])),
            seed=42,
        )

        # Fake fitness
        fitness = np.arange(pop_size, dtype=np.float32)
        population.set_fitness(fitness)

        # Evolve one generation
        new_traits = evolve_generation(
            traits=population.traits,
            fitness=population.fitness,
            elite_count=int(ga_cfg.get("elite_count", 2)),
            crossover_prob=float(ga_cfg.get("crossover_prob", 0.8)),
            mutation_prob=float(ga_cfg.get("mutation_prob", 0.2)),
            mutation_scale=float(ga_cfg.get("mutation_scale", 0.05)),
            trait_low=-1.0,
            trait_high=1.0,
            seed=42,
        )

        dims_ok = check_shape(new_traits, (pop_size, trait_dim), "new_traits")
        if dims_ok:
            tests_passed += 1
    else:
        print(f"  SKIP trait_dim=0, no GA needed")
        tests_passed += 1  # Auto-pass

    # ============================================================
    # Test 6: Metrics computation from rollout
    # ============================================================
    print("\n--- Test 6: Metrics computation ---")
    tests_total += 1

    env4 = DivisionOfLaborEnv(env_cfg)
    env4.reset(seed=42)
    alive4 = env4.get_alive_mask()
    policy4 = RandomPolicy(act_dim=4, seed=42)

    for _ in range(horizon):
        if not np.any(alive4):
            break
        actions4 = policy4.select_actions(env4._get_obs(), env4.traits, alive4)
        _, _, dones4, _ = env4.step(actions4)
        alive4 = env4.get_alive_mask()
        if np.all(dones4):
            break

    metrics = compute_all_metrics(
        traits=env4.traits,
        production_A=env4.production_A,
        production_B=env4.production_B,
        wealth=env4.wealth,
        survival_steps=np.full(n_agents, env4.step_count, dtype=np.float32),
        alive=env4.alive,
        total_output_A=float(np.sum(env4.production_A)),
        total_output_B=float(np.sum(env4.production_B)),
    )

    required_keys = [
        "trait_variance", "specialization_mean", "survival_rate",
        "gini_coefficient", "total_output",
    ]
    all_keys_present = all(k in metrics for k in required_keys)
    if all_keys_present:
        print(f"  OK   All required metrics computed")
        print(f"       specialization_mean={metrics['specialization_mean']:.3f}")
        print(f"       survival_rate={metrics['survival_rate']:.3f}")
        print(f"       gini={metrics['gini_coefficient']:.3f}")
        tests_passed += 1
    else:
        missing = [k for k in required_keys if k not in metrics]
        print(f"  FAIL Missing metrics: {missing}")

    # ============================================================
    # Test 7: Full evolutionary loop (smoke scale)
    # ============================================================
    print("\n--- Test 7: Full GA loop ---")
    tests_total += 1

    from src.evolution.evolutionary_loop import run_evolutionary_loop

    t_start = time.time()
    results = run_evolutionary_loop(config, verbose=False)
    t_elapsed = time.time() - t_start

    gen_count = len(results["generations"])
    if gen_count == n_generations:
        print(f"  OK   GA loop completed {gen_count} generations in {t_elapsed:.1f}s")
        tests_passed += 1
    else:
        print(f"  FAIL Expected {n_generations} generations, got {gen_count}")

    # ============================================================
    # Write output directory
    # ============================================================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "runs" / f"division_smoke_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # config.yaml
    import yaml
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # metrics.json
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # population_summary.csv
    if "final_traits" in results:
        with open(output_dir / "population_summary.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["agent_id", "generation"] + [f"trait_{d}" for d in range(max(trait_dim, 1))] + 
                           ["fitness", "skill_A", "skill_B"])
            final_traits = np.array(results["final_traits"])
            final_fitness = np.array(results["final_fitness"])
            if trait_dim > 0:
                pop = TraitPopulation(pop_size, trait_dim, seed=42)
                pop.traits = final_traits
                skill_A, skill_B = pop.compute_skills()
            else:
                skill_A = np.full(pop_size, 0.5)
                skill_B = np.full(pop_size, 0.5)
            for i in range(pop_size):
                row = [i, n_generations - 1] + list(final_traits[i]) + [
                    float(final_fitness[i]), float(skill_A[i]), float(skill_B[i])
                ]
                writer.writerow(row)

    # README_run.md
    readme = f"""# Division of Labor Smoke Test — {timestamp}

## Configuration
- Config: {args.config}
- n_agents: {n_agents}
- horizon: {horizon}
- trait_dim: {trait_dim}
- generations: {n_generations}
- seed: {args.seed}

## Results
- Tests passed: {tests_passed}/{tests_total}
- Elapsed: {t_elapsed:.1f}s
- Generations completed: {gen_count}

## Commands
```
python scripts/run_division_smoke.py --config configs/division_of_labor/smoke.yaml
```
"""
    with open(output_dir / "README_run.md", "w") as f:
        f.write(readme)

    print(f"\nOutput written to: {output_dir}")
    print(f"  - config.yaml, metrics.json, population_summary.csv, README_run.md")

    # ============================================================
    # Final report
    # ============================================================
    print("\n" + "=" * 60)
    print(f"SMOKE TEST: {tests_passed}/{tests_total} passed")
    if tests_passed == tests_total:
        print("ALL CHECKS PASSED ✓")
    else:
        print(f"{tests_total - tests_passed} FAILURES ✗")
    print("=" * 60)

    return tests_passed == tests_total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
