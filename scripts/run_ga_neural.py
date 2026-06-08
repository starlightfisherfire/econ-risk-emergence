"""Genetic Algorithm for Survival MDP — Neural network version (neuroevolution).

Evolves neural network weights directly.
"""

import sys, os, json, csv
from datetime import datetime

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
import torch
import torch.nn as nn
from src.envs.survival_mdp import SurvivalMDP


class PolicyNet(nn.Module):
    """Simple policy network: obs → (consumption, allocation)."""
    def __init__(self, obs_dim=3, hidden=32, act_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Sigmoid(),  # Output in [0, 1]
        )

    def forward(self, x):
        return self.net(x)

    def get_flat_params(self):
        return torch.cat([p.data.view(-1) for p in self.parameters()])

    def set_flat_params(self, flat):
        idx = 0
        for p in self.parameters():
            size = p.numel()
            p.data.copy_(flat[idx:idx+size].view(p.shape))
            idx += size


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


def evaluate_net(flat_params, config, n_trials=5):
    """Evaluate a neural network policy."""
    net = PolicyNet()
    net.set_flat_params(torch.tensor(flat_params, dtype=torch.float32))
    net.eval()

    total_alive = 0
    total_wealth = 0
    alphas = []
    cs = []

    for trial in range(n_trials):
        cfg = config.copy()
        cfg["seed"] = trial + 12345
        env = SurvivalMDP(cfg)
        obs = env.reset()
        alive = 0

        while True:
            x = torch.tensor([[obs["log_wealth"], obs["energy"], obs["signal"]]], dtype=torch.float32)
            with torch.no_grad():
                action_scaled = net(x).squeeze()
            c = action_scaled[0].item() * config["max_consumption"]
            alpha = action_scaled[1].item() * config["max_allocation"]

            obs, reward, done, info = env.step({"consumption": c, "allocation": alpha})
            alive += 1
            alphas.append(alpha)
            cs.append(c)
            if done:
                break

        total_alive += alive
        total_wealth += obs["wealth"]

    avg_alive = total_alive / n_trials
    avg_wealth = total_wealth / n_trials
    avg_alpha = np.mean(alphas)
    avg_c = np.mean(cs)
    return avg_alive, avg_wealth, avg_alpha, avg_c


def get_param_dim():
    net = PolicyNet()
    return sum(p.numel() for p in net.parameters())


def crossover(p1, p2, method="uniform"):
    """Crossover two parameter vectors."""
    if method == "uniform":
        mask = np.random.random(len(p1)) < 0.5
        return np.where(mask, p1, p2)
    else:  # blend
        alpha = np.random.uniform(0.3, 0.7)
        return alpha * p1 + (1 - alpha) * p2


def mutate(params, mutation_rate=0.1, mutation_scale=0.05):
    """Gaussian mutation on parameter vector."""
    mask = np.random.random(len(params)) < mutation_rate
    noise = np.random.normal(0, mutation_scale, len(params))
    return params + mask * noise


def tournament_select(population, fitnesses, k=3):
    indices = np.random.choice(len(population), size=k, replace=False)
    best = indices[np.argmax([fitnesses[i] for i in indices])]
    return population[best].copy()


def run_neuroevolution(
    pop_size=50,
    n_generations=80,
    elite_frac=0.1,
    mutation_rate=0.1,
    mutation_scale=0.03,
):
    config = make_config()
    param_dim = get_param_dim()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"/home/brucewu/econ_risk_emergence/runs/GA_neural_{ts}"
    os.makedirs(save_dir, exist_ok=True)

    # Initialize population
    population = [np.random.randn(param_dim) * 0.5 for _ in range(pop_size)]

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
        for params in population:
            avg_alive, avg_wealth, avg_alpha, avg_c = evaluate_net(params, config, n_trials=3)
            f_val = avg_alive + min(avg_wealth, 1.0) * 50
            fitnesses.append(f_val)
            details.append((avg_alive, avg_wealth, avg_alpha, avg_c))

        # Sort
        sorted_idx = np.argsort(fitnesses)[::-1]
        best_idx = sorted_idx[0]
        best_fit = fitnesses[best_idx]
        mean_fit = np.mean(fitnesses)
        best_survival = details[best_idx][0]
        best_wealth = details[best_idx][1]
        best_alpha = details[best_idx][2]
        best_c = details[best_idx][3]
        mean_alpha = np.mean([d[2] for d in details])
        mean_c = np.mean([d[3] for d in details])

        # Log
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([gen, best_fit, mean_fit, best_alpha, best_c,
                             mean_alpha, mean_c, best_survival, best_wealth])

        if (gen + 1) % 3 == 0:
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
            child = crossover(p1, p2, method="blend")
            child = mutate(child, mutation_rate, mutation_scale)
            next_pop.append(child)

        population = next_pop

    # Final evaluation
    print(f"\n{'='*65}")
    best_params = population[0]
    avg_alive, avg_wealth, avg_alpha, avg_c = evaluate_net(best_params, config, n_trials=100)
    print(f"Final best agent (100 trials):")
    print(f"  Avg α = {avg_alpha:.4f}")
    print(f"  Avg c = {avg_c:.4f}")
    print(f"  Survival = {avg_alive:.0f}/360 months")
    print(f"  Final wealth = {avg_wealth:.4f}")

    # Save
    np.save(f"{save_dir}/best_params.npy", best_params)
    with open(f"{save_dir}/result.json", "w") as f:
        json.dump({"avg_alpha": avg_alpha, "avg_c": avg_c,
                    "avg_survival": avg_alive, "avg_wealth": avg_wealth}, f, indent=2)

    # Save best model
    net = PolicyNet()
    net.set_flat_params(torch.tensor(best_params, dtype=torch.float32))
    torch.save(net.state_dict(), f"{save_dir}/best_model.pt")

    print(f"\nResults saved to: {save_dir}/")
    return save_dir


if __name__ == "__main__":
    run_neuroevolution()
