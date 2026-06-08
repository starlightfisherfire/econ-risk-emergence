"""Evolutionary loop: GA outer loop + inner policy evaluation.

Orchestrates the bi-level optimization:
- Outer: GA evolves trait vectors z_i via fitness selection
- Inner: Policy evaluates each agent in the environment
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
import json
import time

from src.evolution.trait_population import TraitPopulation
from src.evolution.genetic_ops import evolve_generation
from src.envs.division_of_labor_env import DivisionOfLaborEnv
from src.agents.conditioned_policy import make_policy, Policy


def compute_fitness(
    survival_steps: np.ndarray,
    final_wealth: np.ndarray,
    contribution: np.ndarray,
    beta: float = 0.1,
    gamma: float = 0.01,
) -> np.ndarray:
    """Compute fitness from episode statistics.

    fitness_i = survival_steps_i + beta * log(1 + final_wealth_i) + gamma * contribution_i

    Args:
        survival_steps: (n_agents,) number of steps each agent survived
        final_wealth: (n_agents,) final wealth of each agent
        contribution: (n_agents,) total production contribution
        beta: Log wealth weight
        gamma: Contribution weight

    Returns:
        fitness: (n_agents,) fitness values
    """
    wealth_term = beta * np.log(1.0 + np.maximum(final_wealth, 0.0))
    contribution_term = gamma * contribution
    return survival_steps.astype(np.float32) + wealth_term.astype(np.float32) + contribution_term.astype(np.float32)


def run_inner_evaluation(
    env: DivisionOfLaborEnv,
    policy: Policy,
    traits: np.ndarray,
    seed: int = 42,
) -> dict:
    """Run one episode with given traits and policy.

    Returns episode statistics per agent.

    Args:
        env: Environment instance
        policy: Policy that maps obs → actions
        traits: (n_agents, trait_dim) trait vectors
        seed: Random seed

    Returns:
        dict with keys: survival_steps, final_wealth, contribution, traj_length
    """
    obs = env.reset(seed=seed, traits=traits)
    n_agents = env.n_agents

    survival_steps = np.zeros(n_agents, dtype=np.float32)
    final_wealth = np.zeros(n_agents, dtype=np.float32)
    total_production = np.zeros(n_agents, dtype=np.float32)

    done = False
    while not done:
        alive = env.get_alive_mask()
        actions = policy.select_actions(obs, traits, alive)
        obs, rewards, dones, info = env.step(actions)

        # Update survival counter for alive agents
        survival_steps[alive] += 1.0
        total_production[alive] += rewards[alive]

        if info["episode_done"]:
            done = True

    final_wealth = env.wealth.copy()
    contribution = total_production  # simplified: total reward as contribution proxy

    return {
        "survival_steps": survival_steps,
        "final_wealth": final_wealth,
        "contribution": contribution,
        "traj_length": env.step_count,
    }


def run_evolutionary_loop(
    config: dict,
    output_dir: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run the full GA + inner evaluation loop.

    Args:
        config: Full experiment config (merged base + overrides)
        output_dir: Directory to save results (auto-generated if None)
        verbose: Print progress

    Returns:
        results: dict with per-generation metrics and final population
    """
    env_cfg = config.get("env", {})
    ga_cfg = config.get("ga", {})
    seed = config.get("seed", 42)

    # GA enabled check
    ga_enabled = ga_cfg.get("enabled", True)
    n_generations = int(ga_cfg.get("n_generations", 50))
    if not ga_enabled:
        n_generations = 1

    # Create population
    pop_size = int(ga_cfg.get("population_size", env_cfg.get("n_agents", 16)))
    trait_dim = int(env_cfg.get("trait_dim", 2))
    trait_bounds = tuple(ga_cfg.get("trait_bounds", [-1.0, 1.0]))

    population = TraitPopulation(
        population_size=pop_size,
        trait_dim=trait_dim,
        trait_bounds=trait_bounds,
        skill_direction_A=np.array(env_cfg.get("skill_direction_A", [1.0, 0.0]), dtype=np.float32),
        skill_direction_B=np.array(env_cfg.get("skill_direction_B", [0.0, 1.0]), dtype=np.float32),
        skill_baseline=float(env_cfg.get("skill_baseline", 0.2)),
        skill_scale=float(env_cfg.get("skill_scale", 0.5)),
        seed=seed,
    )

    # Create environment (n_agents = pop_size for simplicity)
    env = DivisionOfLaborEnv({**env_cfg, "n_agents": pop_size, "seed": seed})

    # Create policy
    policy = make_policy(config)

    # Fitness parameters
    fitness_beta = float(ga_cfg.get("fitness_beta", 0.1))
    fitness_gamma = float(ga_cfg.get("fitness_gamma", 0.01))
    elite_count = int(ga_cfg.get("elite_count", 2))
    crossover_prob = float(ga_cfg.get("crossover_prob", 0.8))
    mutation_prob = float(ga_cfg.get("mutation_prob", 0.2))
    mutation_scale = float(ga_cfg.get("mutation_scale", 0.05))

    # Results storage
    generations = []
    t_start = time.time()

    for gen in range(n_generations):
        population.generation = gen
        traits = population.get_traits()

        # Inner evaluation
        ep_result = run_inner_evaluation(
            env=env,
            policy=policy,
            traits=traits,
            seed=seed + gen,
        )

        # Compute fitness
        fitness = compute_fitness(
            survival_steps=ep_result["survival_steps"],
            final_wealth=ep_result["final_wealth"],
            contribution=ep_result["contribution"],
            beta=fitness_beta,
            gamma=fitness_gamma,
        )
        population.set_fitness(fitness)

        # Record generation metrics
        trait_stats = population.trait_stats()
        gen_data = {
            "generation": gen,
            **trait_stats,
            "survival_steps_mean": float(np.mean(ep_result["survival_steps"])),
            "survival_steps_max": float(np.max(ep_result["survival_steps"])),
            "final_wealth_mean": float(np.mean(ep_result["final_wealth"])),
            "final_wealth_std": float(np.std(ep_result["final_wealth"])),
            "traj_length": ep_result["traj_length"],
        }
        generations.append(gen_data)

        if verbose:
            print(
                f"Gen {gen:3d}/{n_generations} | "
                f"fitness mean={trait_stats['mean_fitness']:.2f} max={trait_stats['max_fitness']:.2f} | "
                f"survival mean={gen_data['survival_steps_mean']:.1f} | "
                f"trait_var={trait_stats['trait_variance']:.4f}"
            )

        # GA step (except last generation)
        if gen < n_generations - 1 and ga_enabled and trait_dim > 0:
            new_traits = evolve_generation(
                traits=population.traits,
                fitness=population.fitness,
                elite_count=elite_count,
                crossover_prob=crossover_prob,
                mutation_prob=mutation_prob,
                mutation_scale=mutation_scale,
                trait_low=trait_bounds[0],
                trait_high=trait_bounds[1],
                seed=seed + gen + 1000,
            )
            population.traits = new_traits

    t_elapsed = time.time() - t_start

    results = {
        "generations": generations,
        "final_traits": population.get_traits().tolist(),
        "final_fitness": population.fitness.tolist(),
        "config": config,
        "elapsed_seconds": t_elapsed,
    }

    if verbose:
        print(f"\nDone. {n_generations} generations in {t_elapsed:.1f}s")

    return results
