"""Run multiple PPO experiments in parallel.

Configs:
  A: Baseline (horizon=300, default reward)
  B: Warm start (horizon=500, init α=0.5)
  C: High entropy (horizon=500, entropy_coeff=0.05)
  D: Horizon=300 + adjusted reward (+5/-10)
"""

import sys, os, json, csv, argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
import torch
from src.envs.survival_mdp import SurvivalMDP
from src.agents.ppo_agent import PPOAgent


def make_s1_config(overrides=None):
    """S1 near-fair config from param sweep."""
    config = {
        "horizon": 500,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.005,
        "rf_rate": 0.0,
        "absorb_wealth_floor": 0.01,
        "absorb_energy_floor": 0.0,
        "alive_reward": 1.0,
        "death_penalty": -100.0,
        "max_consumption": 0.3,
        "max_allocation": 1.0,
        "use_two_point_return": True,
        "win_prob": 0.48,
        "win_return": 0.35,
        "loss_return": -0.30,
        "seed": 42,
    }
    if overrides:
        config.update(overrides)
    return config


EXPERIMENTS = {
    "A_horizon300": {
        "desc": "Horizon=300, default reward",
        "config_overrides": {"horizon": 300},
        "agent_kwargs": {"entropy_coeff": 0.02},
        "n_episodes": 600,
        "log_interval": 20,
        "warm_start_alpha": None,
    },
    "B_warm_start": {
        "desc": "Horizon=500, warm start α=0.5",
        "config_overrides": {},
        "agent_kwargs": {"entropy_coeff": 0.02},
        "n_episodes": 600,
        "log_interval": 20,
        "warm_start_alpha": 0.5,
    },
    "C_high_entropy": {
        "desc": "Horizon=500, entropy_coeff=0.05",
        "config_overrides": {},
        "agent_kwargs": {"entropy_coeff": 0.05},
        "n_episodes": 600,
        "log_interval": 20,
        "warm_start_alpha": None,
    },
    "D_h300_adj_reward": {
        "desc": "Horizon=300, alive=+5, death=-10",
        "config_overrides": {"horizon": 300, "alive_reward": 5.0, "death_penalty": -10.0},
        "agent_kwargs": {"entropy_coeff": 0.02},
        "n_episodes": 600,
        "log_interval": 20,
        "warm_start_alpha": None,
    },
}


def collect_trajectory(env, agent, max_steps):
    """Collect one full episode trajectory."""
    obs = env.reset()
    buffer = {
        "obs": [], "raw_actions": [], "actions": [],
        "log_probs": [], "rewards": [], "values": [], "dones": [],
    }
    total_reward = 0.0
    alive_steps = 0

    for _ in range(max_steps):
        action_dict, info = agent.select_action(obs)
        buffer["obs"].append([obs["log_wealth"], obs["energy"], obs["signal"]])
        buffer["raw_actions"].append(info["raw_action"])
        buffer["actions"].append([action_dict["consumption"], action_dict["allocation"]])
        buffer["log_probs"].append(info["log_prob"])
        buffer["values"].append(info["value"])

        next_obs, reward, done, env_info = env.step(action_dict)
        buffer["rewards"].append(reward)
        buffer["dones"].append(float(done))
        total_reward += reward
        alive_steps += 1
        obs = next_obs
        if done:
            break

    if not done:
        _, _, last_val = agent.net(agent._obs_to_tensor(obs).unsqueeze(0))
        buffer["values"].append(last_val.item())
    else:
        buffer["values"].append(0.0)

    return buffer, total_reward, alive_steps, env_info


def warm_start_policy(agent, alpha, consumption=0.02):
    """Pre-train policy to output a specific alpha via supervised learning."""
    optimizer = torch.optim.Adam(agent.net.parameters(), lr=1e-3)
    for _ in range(200):
        obs = torch.randn(32, 3)  # random observations
        mean, std, _ = agent.net(obs)
        # Target: sigmoid(mean) ≈ alpha → mean ≈ sigmoid_inv(alpha)
        target_logit = torch.log(torch.tensor(alpha / (1 - alpha + 1e-8)))
        target = torch.full_like(mean[:, 1], target_logit)
        loss = torch.nn.functional.mse_loss(mean[:, 1], target) + \
               torch.nn.functional.mse_loss(mean[:, 0], torch.zeros_like(mean[:, 0]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def run_experiment(exp_name, exp_config, base_dir):
    """Run a single experiment."""
    config = make_s1_config(exp_config["config_overrides"])
    horizon = config["horizon"]
    n_episodes = exp_config["n_episodes"]
    log_interval = exp_config["log_interval"]

    save_dir = f"{base_dir}/{exp_name}"
    os.makedirs(save_dir, exist_ok=True)

    agent = PPOAgent(
        obs_dim=3, act_dim=2, hidden=64,
        lr=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_epsilon=0.2, value_coeff=0.5,
        max_grad_norm=0.5, n_epochs=4, batch_size=64,
        act_limits=(config["max_consumption"], config["max_allocation"]),
        **exp_config["agent_kwargs"],
    )

    # Warm start
    if exp_config.get("warm_start_alpha"):
        warm_start_policy(agent, exp_config["warm_start_alpha"])

    csv_path = f"{save_dir}/training_log.csv"
    csv_fields = ["episode", "total_reward", "alive_steps", "final_wealth",
                  "survived", "consumption_mean", "allocation_mean",
                  "policy_loss", "value_loss", "entropy"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump({"description": exp_config["desc"], "config": config,
                    "agent_kwargs": exp_config["agent_kwargs"],
                    "warm_start_alpha": exp_config.get("warm_start_alpha")}, f, indent=2)

    best_survival = 0.0

    for ep in range(n_episodes):
        c = config.copy()
        c["seed"] = ep + 42 * 1000
        env = SurvivalMDP(c)
        buffer, total_reward, alive_steps, info = collect_trajectory(env, agent, max_steps=horizon)
        loss_info = agent.update(buffer)

        survived = alive_steps >= horizon and not info.get("bankrupt", True)
        final_wealth = info.get("raw_wealth", 0)
        actions = buffer["actions"]
        c_mean = np.mean([a[0] for a in actions]) if actions else 0
        a_mean = np.mean([a[1] for a in actions]) if actions else 0

        row = {
            "episode": ep, "total_reward": total_reward, "alive_steps": alive_steps,
            "final_wealth": final_wealth, "survived": int(survived),
            "consumption_mean": c_mean, "allocation_mean": a_mean,
            "policy_loss": loss_info["policy_loss"], "value_loss": loss_info["value_loss"],
            "entropy": loss_info["entropy"],
        }
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writerow(row)

        if (ep + 1) % log_interval == 0:
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            recent = rows[-log_interval:]
            avg_surv = np.mean([int(r["survived"]) for r in recent])
            avg_life = np.mean([float(r["alive_steps"]) for r in recent])

            if avg_surv > best_survival:
                best_survival = avg_surv
                agent.save(f"{save_dir}/best_model.pt")

            # Print progress (last line only for parallel readability)
            print(f"[{exp_name}] ep={ep+1:>4} life={avg_life:>5.0f} "
                  f"surv={avg_surv:>5.1%} α={a_mean:.3f} c={c_mean:.3f}")

    agent.save(f"{save_dir}/final_model.pt")
    return exp_name, best_survival


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS.keys()),
                        help="Which experiments to run")
    parser.add_argument("--parallel", action="store_true", help="Run in parallel")
    args = parser.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = f"/home/brucewu/econ_risk_emergence/runs/ppo_experiments_{ts}"
    os.makedirs(base_dir, exist_ok=True)

    # Save experiment manifest
    with open(f"{base_dir}/manifest.json", "w") as f:
        json.dump({k: v for k, v in EXPERIMENTS.items() if k in args.experiments}, f, indent=2)

    print(f"Running {len(args.experiments)} experiments → {base_dir}/")
    print(f"Experiments: {', '.join(args.experiments)}")
    print("=" * 70)

    if args.parallel:
        with ProcessPoolExecutor(max_workers=min(len(args.experiments), 4)) as pool:
            futures = {
                pool.submit(run_experiment, name, EXPERIMENTS[name], base_dir): name
                for name in args.experiments
            }
            for future in as_completed(futures):
                name, surv = future.result()
                print(f"\n✅ {name} done, best survival: {surv:.1%}")
    else:
        for name in args.experiments:
            print(f"\n--- Starting {name}: {EXPERIMENTS[name]['desc']} ---")
            _, surv = run_experiment(name, EXPERIMENTS[name], base_dir)
            print(f"✅ {name} done, best survival: {surv:.1%}")

    print(f"\n{'=' * 70}")
    print(f"All results in: {base_dir}/")


if __name__ == "__main__":
    main()
