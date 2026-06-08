"""D experiment extended: Horizon=300 + adjusted reward, 2000 episodes."""

import sys, os, json, csv
from datetime import datetime

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.ppo_agent import PPOAgent


def make_config(horizon=300):
    return {
        "horizon": horizon,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.005,
        "rf_rate": 0.0,
        "absorb_wealth_floor": 0.01,
        "absorb_energy_floor": 0.0,
        "alive_reward": 5.0,
        "death_penalty": -10.0,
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


def run_experiment(name, horizon, n_episodes, log_interval=50):
    config = make_config(horizon)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"/home/brucewu/econ_risk_emergence/runs/{name}_{ts}"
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
                  "survived", "consumption_mean", "allocation_mean",
                  "policy_loss", "value_loss", "entropy"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump({"name": name, "horizon": horizon, "n_episodes": n_episodes, "config": config}, f, indent=2)

    best_survival = 0.0

    print(f"{'Ep':>5} {'Reward':>8} {'Life':>5} {'Surv':>6} {'α':>6} {'c':>6} {'Ent':>6}")
    print("-" * 55)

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
            avg_reward = np.mean([float(r["total_reward"]) for r in recent])

            if avg_surv > best_survival:
                best_survival = avg_surv
                agent.save(f"{save_dir}/best_model.pt")

            print(f"{ep+1:>5} {avg_reward:>8.1f} {avg_life:>5.0f} {avg_surv:>5.1%} "
                  f"{a_mean:>6.3f} {c_mean:>6.3f} {loss_info['entropy']:>6.3f}")

    agent.save(f"{save_dir}/final_model.pt")

    # Final stats
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    total_surv = np.mean([int(r["survived"]) for r in rows])
    total_life = np.mean([float(r["alive_steps"]) for r in rows])
    final_alpha = np.mean([float(r["allocation_mean"]) for r in rows[-100:]])
    final_c = np.mean([float(r["consumption_mean"]) for r in rows[-100:]])

    print(f"\n{'='*55}")
    print(f"  {name} FINAL SUMMARY")
    print(f"  Horizon: {horizon}, Episodes: {n_episodes}")
    print(f"  Overall survival: {total_surv:.1%}")
    print(f"  Overall avg life: {total_life:.0f}")
    print(f"  Last 100ep avg α: {final_alpha:.3f}")
    print(f"  Last 100ep avg c: {final_c:.3f}")
    print(f"  Saved to: {save_dir}/")
    print(f"{'='*55}")

    return save_dir, total_surv, final_alpha


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--log-interval", type=int, default=50)
    args = parser.parse_args()

    run_experiment("D_extended", args.horizon, args.episodes, args.log_interval)
