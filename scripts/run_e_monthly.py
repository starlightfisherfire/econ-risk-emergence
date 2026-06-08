"""Experiment E: Monthly model with income/expenses, Horizon=360 (30 years).

Economic interpretation:
- Each step = 1 month
- income_floor = monthly labor income (net of fixed expenses)
- energy_decay = monthly cost of living (energy depletion)
- Agent must balance consumption (energy) vs. investment (wealth)
"""

import sys, os, json, csv
from datetime import datetime

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.ppo_agent import PPOAgent


def make_monthly_config():
    """
    Monthly survival model (30 years = 360 months).

    Economic assumptions:
    - Initial wealth = 1.0 (normalized, e.g., 10 years of expenses)
    - Monthly labor income = 0.008 (net of fixed expenses, ~9.6% of initial wealth/year)
    - Monthly energy decay = 0.005 (cost of living)
    - Energy conversion = 0.3 (consumption efficiency)
    - Market: near-fair with positive skew (S1 config)
    """
    return {
        "horizon": 360,              # 30 years × 12 months
        "initial_wealth": 1.0,       # Normalized initial wealth
        "initial_energy": 1.0,       # Full energy
        "energy_decay": 0.005,       # Monthly cost of living (energy depletion)
        "energy_conversion": 0.3,    # Consumption → energy efficiency
        "income_floor": 0.008,       # Monthly labor income (net of fixed expenses)
        "rf_rate": 0.001,            # Monthly risk-free rate (~1.2% annual)
        "absorb_wealth_floor": 0.01, # Bankruptcy threshold
        "absorb_energy_floor": 0.0,  # Energy depletion threshold
        "alive_reward": 5.0,         # Reward for surviving one month
        "death_penalty": -10.0,      # Penalty for bankruptcy
        "max_consumption": 0.3,      # Max consumption ratio
        "max_allocation": 1.0,       # Max risky allocation
        "use_two_point_return": True,
        "win_prob": 0.48,            # Slightly negative drift
        "win_return": 0.35,          # Monthly win return (+35%)
        "loss_return": -0.30,        # Monthly loss return (-30%)
        "seed": 42,
    }


def collect_trajectory(env, agent, max_steps):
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


def run_experiment(n_episodes=2000, log_interval=100):
    config = make_monthly_config()
    horizon = config["horizon"]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"/home/brucewu/econ_risk_emergence/runs/E_monthly_{ts}"
    os.makedirs(save_dir, exist_ok=True)

    agent = PPOAgent(
        obs_dim=3, act_dim=2, hidden=64,
        lr=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_epsilon=0.2, entropy_coeff=0.02, value_coeff=0.5,
        max_grad_norm=0.5, n_epochs=4, batch_size=64,
        act_limits=(config["max_consumption"], config["max_allocation"]),
    )

    csv_path = f"{save_dir}/training_log.csv"
    csv_fields = ["episode", "total_reward", "alive_steps", "final_wealth",
                  "final_energy", "survived", "consumption_mean", "allocation_mean",
                  "policy_loss", "value_loss", "entropy"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump({
            "description": "Monthly model with income/expenses (30 years)",
            "config": config,
            "economic_interpretation": {
                "horizon": "360 months = 30 years",
                "income_floor": "Monthly labor income (net of fixed expenses) = 0.96% of initial wealth",
                "energy_decay": "Monthly cost of living = 0.5% of initial wealth",
                "rf_rate": "Monthly risk-free rate = 0.1% (~1.2% annual)",
                "market": "Near-fair with positive skew (win_prob=0.48)",
            }
        }, f, indent=2)

    best_survival = 0.0

    print(f"{'Ep':>5} {'Reward':>8} {'Life':>5} {'Surv':>6} {'α':>6} {'c':>6} {'W_end':>8} {'E_end':>6}")
    print("-" * 65)

    for ep in range(n_episodes):
        c = config.copy()
        c["seed"] = ep + 42 * 1000
        env = SurvivalMDP(c)
        buffer, total_reward, alive_steps, info = collect_trajectory(env, agent, max_steps=horizon)
        loss_info = agent.update(buffer)

        survived = alive_steps >= horizon and not info.get("bankrupt", True)
        final_wealth = info.get("raw_wealth", 0)
        final_energy = info.get("raw_energy", 0)
        actions = buffer["actions"]
        c_mean = np.mean([a[0] for a in actions]) if actions else 0
        a_mean = np.mean([a[1] for a in actions]) if actions else 0

        row = {
            "episode": ep, "total_reward": total_reward, "alive_steps": alive_steps,
            "final_wealth": final_wealth, "final_energy": final_energy,
            "survived": int(survived),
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

            print(f"{ep+1:>5} {np.mean([float(r['total_reward']) for r in recent]):>8.1f} "
                  f"{avg_life:>5.0f} {avg_surv:>5.1%} {a_mean:>6.3f} {c_mean:>6.3f} "
                  f"{final_wealth:>8.3f} {final_energy:>6.3f}")

    agent.save(f"{save_dir}/final_model.pt")

    # Final stats
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    total_surv = np.mean([int(r["survived"]) for r in rows])
    total_life = np.mean([float(r["alive_steps"]) for r in rows])
    final_alpha = np.mean([float(r["allocation_mean"]) for r in rows[-100:]])
    final_c = np.mean([float(r["consumption_mean"]) for r in rows[-100:]])

    print(f"\n{'='*65}")
    print(f"  E_monthly FINAL SUMMARY")
    print(f"  Horizon: {horizon} months (30 years)")
    print(f"  Overall survival: {total_surv:.1%}")
    print(f"  Overall avg life: {total_life:.0f} months ({total_life/12:.1f} years)")
    print(f"  Last 100ep avg α: {final_alpha:.3f}")
    print(f"  Last 100ep avg c: {final_c:.3f}")
    print(f"  Saved to: {save_dir}/")
    print(f"{'='*65}")

    return save_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--log-interval", type=int, default=100)
    args = parser.parse_args()

    run_experiment(args.episodes, args.log_interval)
