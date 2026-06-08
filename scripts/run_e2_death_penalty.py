"""Experiment E2: Monthly model with varying death penalties.

Tests: -10, -50, -100, -200 with monthly income=0.008
"""

import sys, os, json, csv
from datetime import datetime

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.ppo_agent import PPOAgent


def make_config(death_penalty=-100):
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
        "death_penalty": death_penalty,
        "max_consumption": 0.3,
        "max_allocation": 1.0,
        "use_two_point_return": True,
        "win_prob": 0.48,
        "win_return": 0.35,
        "loss_return": -0.30,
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


def run_single(death_penalty, n_episodes=1500, log_interval=100):
    config = make_config(death_penalty)
    horizon = config["horizon"]

    agent = PPOAgent(
        obs_dim=3, act_dim=2, hidden=64,
        lr=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_epsilon=0.2, entropy_coeff=0.02, value_coeff=0.5,
        max_grad_norm=0.5, n_epochs=4, batch_size=64,
        act_limits=(config["max_consumption"], config["max_allocation"]),
    )

    surv_history = []
    alpha_history = []
    c_history = []

    for ep in range(n_episodes):
        c = config.copy()
        c["seed"] = ep + 42 * 1000
        env = SurvivalMDP(c)
        buffer, total_reward, alive_steps, info = collect_trajectory(env, agent, max_steps=horizon)
        agent.update(buffer)

        survived = alive_steps >= horizon and not info.get("bankrupt", True)
        actions = buffer["actions"]
        c_mean = np.mean([a[0] for a in actions]) if actions else 0
        a_mean = np.mean([a[1] for a in actions]) if actions else 0

        surv_history.append(int(survived))
        alpha_history.append(a_mean)
        c_history.append(c_mean)

    # Stats
    last_100_surv = np.mean(surv_history[-100:])
    last_100_alpha = np.mean(alpha_history[-100:])
    last_100_c = np.mean(c_history[-100:])
    overall_surv = np.mean(surv_history)

    return {
        "death_penalty": death_penalty,
        "overall_survival": overall_surv,
        "last100_survival": last_100_surv,
        "last100_alpha": last_100_alpha,
        "last100_c": last_100_c,
    }


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"/home/brucewu/econ_risk_emergence/runs/E2_death_penalty_{ts}"
    os.makedirs(save_dir, exist_ok=True)

    penalties = [-10, -50, -100, -200]
    n_episodes = 1500

    print(f"{'Penalty':>10} {'Overall%':>10} {'Last100%':>10} {'α':>8} {'c':>8}")
    print("-" * 50)

    results = []
    for dp in penalties:
        print(f"Running death_penalty={dp}...")
        r = run_single(dp, n_episodes=n_episodes, log_interval=100)
        results.append(r)
        print(f"{dp:>10} {r['overall_survival']:>9.1%} {r['last100_survival']:>9.1%} "
              f"{r['last100_alpha']:>8.3f} {r['last100_c']:>8.3f}")

    # Save
    with open(f"{save_dir}/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Results saved to: {save_dir}/results.json")


if __name__ == "__main__":
    main()
