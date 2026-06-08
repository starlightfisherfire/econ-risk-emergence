"""Genetic Algorithm for Survival MDP — Simple version (evolve α, c).

Each agent = fixed policy (α, c).
Fitness = survival time + final wealth.
"""

import sys, os, json, csv
from datetime import datetime

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
from src.envs.survival_mdp import SurvivalMDP


def make_config():
    return {
        "horizon": 360,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.008,
        "rf_rate": 0.001,
        "absorb_wealth_floor": 0.01,
        "absorb_energy_floor": 0.0,
        "alive_reward": 5.0,
        "death_penalty": -100.0,
        "max_consumption": 0.3,
        "max_allocation": 1.0,
        "use_two_point_return": True,
        "win_prob": 0.48,
        "win_return": 0.35,
        "loss_return": -0.30,
    }


def evaluate_agent(alpha, c, config, n_trials=10):
    """Evaluate a fixed policy over multiple trials."""
    total_alive = 0
    total_wealth = 0
    for trial in range(n_trials):
        cfg = config.copy()
        cfg["seed"] = trial + 12345
        env = SurvivalMDP(cfg)
        obs = env.reset()
        alive = 0
        while True:
            action = {"consumption": c, "allocation": alpha}
            obs, reward, done, info = env.step(action)
            alive += 1
            if done:
                break
        total_alive += alive
        total_wealth += obs["wealth"]
    avg_alive = total_alive / n_trials
    avg_wealth = total_wealth / n_trials
    return avg_alive, avg_wealth


def fitness(alpha, c, config):
    """Fitness = survival time + wealth bonus."""
    avg_alive, avg_wealth = evaluate_agent(alpha, c, config, n_trials=5)
    # Normalize: survival out of 360, wealth capped at 1.0
    return avg_alive + min(avg_wealth, 1.0) * 50


def crossover(parent1, parent2):
    """Uniform crossover."""
    alpha = parent1["alpha"] if np.random.random() < 0.5 else parent2["alpha"]
    c = parent1["c"] if np.random.random() < 0.5 else parent2["c"]
    return alpha, c


def mutate(alpha, c, mutation_rate=0.1, mutation_scale=0.05):
    """Gaussian mutation."""
    alpha += np.random.normal(0, mutation_scale) * (np.random.random() < mutation_rate)
    c += np.random.normal(0, mutation_scale * 0.5) * (np.random.random() < mutation_rate)
    return np.clip(alpha, 0.01, 0.99), np.clip(c, 0.01, 0.29)


def tournament_select(population, fitnesses, k=3):
    """Tournament selection."""
    indices = np.random.choice(len(population), size=k, replace=False)
    best = indices[np.argmax([fitnesses[i] for i in indices])]
    return population[best]


def run_ga(
    pop_size=50,
    n_generations=100,
    elite_frac=0.1,
    mutation_rate=0.15,
    mutation_scale=0.05,
):
    config = make_config()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"/home/brucewu/econ_risk_emergence/runs/GA_simple_{ts}"
    os.makedirs(save_dir, exist_ok=True)

    # Initialize population
    population = []
    for _ in range(pop_size):
        alpha = np.random.uniform(0.05, 0.95)
        c = np.random.uniform(0.02, 0.25)
        population.append({"alpha": alpha, "c": c})

    # CSV log
    csv_path = f"{save_dir}/ga_log.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "best_fitness", "mean_fitness",
                         "best_alpha", "best_c", "mean_alpha", "mean_c",
                         "best_survival", "best_wealth"])

    print(f"{'Gen':>4} {'BestFit':>8} {'MeanFit':>8} {'Bestα':>7} {'BestC':>7} "
          f"{'Meanα':>7} {'Surv':>6} {'W':>6}")
    print("-" * 65)

    for gen in range(n_generations):
        # Evaluate
        fitnesses = []
        details = []
        for ind in population:
            avg_alive, avg_wealth = evaluate_agent(ind["alpha"], ind["c"], config, n_trials=5)
            f_val = avg_alive + min(avg_wealth, 1.0) * 50
            fitnesses.append(f_val)
            details.append((avg_alive, avg_wealth))

        # Sort by fitness
        sorted_idx = np.argsort(fitnesses)[::-1]
        best_idx = sorted_idx[0]
        best_fit = fitnesses[best_idx]
        mean_fit = np.mean(fitnesses)
        best_alpha = population[best_idx]["alpha"]
        best_c = population[best_idx]["c"]
        mean_alpha = np.mean([p["alpha"] for p in population])
        mean_c = np.mean([p["c"] for p in population])
        best_survival = details[best_idx][0]
        best_wealth = details[best_idx][1]

        # Log
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([gen, best_fit, mean_fit, best_alpha, best_c,
                             mean_alpha, mean_c, best_survival, best_wealth])

        if (gen + 1) % 5 == 0:
            print(f"{gen+1:>4} {best_fit:>8.1f} {mean_fit:>8.1f} {best_alpha:>7.3f} "
                  f"{best_c:>7.3f} {mean_alpha:>7.3f} {best_survival:>6.0f} {best_wealth:>6.3f}")

        # Elitism
        n_elite = max(1, int(pop_size * elite_frac))
        elite = [population[i].copy() for i in sorted_idx[:n_elite]]

        # Next generation
        next_pop = list(elite)
        while len(next_pop) < pop_size:
            p1 = tournament_select(population, fitnesses)
            p2 = tournament_select(population, fitnesses)
            alpha, c = crossover(p1, p2)
            alpha, c = mutate(alpha, c, mutation_rate, mutation_scale)
            next_pop.append({"alpha": alpha, "c": c})

        population = next_pop

    # Final evaluation with more trials
    print(f"\n{'='*65}")
    print("Final best agent (100 trials):")
    best = population[0]
    avg_alive, avg_wealth = evaluate_agent(best["alpha"], best["c"], config, n_trials=100)
    print(f"  α = {best['alpha']:.4f}")
    print(f"  c = {best['c']:.4f}")
    print(f"  Survival = {avg_alive:.0f}/360 months")
    print(f"  Final wealth = {avg_wealth:.4f}")

    # Save
    with open(f"{save_dir}/result.json", "w") as f:
        json.dump({"best_alpha": best["alpha"], "best_c": best["c"],
                    "avg_survival": avg_alive, "avg_wealth": avg_wealth}, f, indent=2)

    print(f"\nResults saved to: {save_dir}/")
    return save_dir


if __name__ == "__main__":
    run_ga()
