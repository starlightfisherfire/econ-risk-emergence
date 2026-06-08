#!/usr/bin/env python3
"""
Experiment 3: Absorption State Ablation
=======================================
Causal smoking gun: Does survival pressure drive risk aversion,
or is it just algorithmic bias from PPO?

Trains TWO agents under identical conditions, differing only in
whether the absorbing (bankruptcy/death) state is active.

Hypothesis:
  WITH absorbing state    → agent learns conservative alpha (risk-averse)
  WITHOUT absorbing state → agent learns aggressive alpha (or collapses)

If both learn similar alpha → algorithmic bias.
If alpha_no_absorb >> alpha_with_absorb → survival pressure is the causal driver.

Usage:
    python scripts/run_absorption_ablation.py [--episodes 600] [--seed 42]
"""

import sys, os, json, csv, argparse, time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.ppo_agent import PPOAgent


# ── Base Config (same for both conditions) ──────────────

def make_base_config(seed=42, death_penalty=-100.0):
    """Base config matching S1 near_fair (same as sweep + existing PPO runs)."""
    return {
        "horizon": 500,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.005,
        "rf_rate": 0.0,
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
        "seed": seed,
    }


def make_config_with_absorb(seed=42, death_penalty=-100.0):
    """Config WITH absorbing state (normal Survival MDP)."""
    cfg = make_base_config(seed, death_penalty)
    cfg["disable_absorbing_state"] = False
    return cfg


def make_config_no_absorb(seed=42, death_penalty=-100.0):
    """Config WITHOUT absorbing state (ablation)."""
    cfg = make_base_config(seed, death_penalty)
    cfg["disable_absorbing_state"] = True
    return cfg


# ── Training Loop ───────────────────────────────────────

def collect_trajectory(env, agent, max_steps=500):
    """Collect one episode, return buffer + stats."""
    obs = env.reset()
    buffer = {
        "obs": [], "raw_actions": [], "actions": [],
        "log_probs": [], "rewards": [], "values": [], "dones": [],
    }
    total_reward = 0.0
    alive_steps = 0

    for step in range(max_steps):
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

    # Bootstrap value for GAE
    if not done:
        with torch.no_grad():
            _, _, last_val = agent.net(agent._obs_to_tensor(obs).unsqueeze(0))
        buffer["values"].append(last_val.item())
    else:
        buffer["values"].append(0.0)

    return buffer, total_reward, alive_steps, env_info


def train_one_agent(config: dict, n_episodes: int, label: str, save_dir: str):
    """Train one PPO agent under the given config. Returns training log."""
    os.makedirs(save_dir, exist_ok=True)

    agent = PPOAgent(
        obs_dim=3, act_dim=2, hidden=64,
        lr=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_epsilon=0.2, entropy_coeff=0.02,
        value_coeff=0.5, max_grad_norm=0.5,
        n_epochs=4, batch_size=64,
        act_limits=(config["max_consumption"], config["max_allocation"]),
    )

    csv_path = os.path.join(save_dir, "training_log.csv")
    fields = [
        "episode", "total_reward", "alive_steps", "final_wealth",
        "survived", "consumption_mean", "allocation_mean",
        "policy_loss", "value_loss", "entropy",
    ]

    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    # Save config
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    best_survival = 0.0
    start_time = time.time()

    for ep in range(n_episodes):
        cfg = config.copy()
        cfg["seed"] = ep + config["seed"] * 1000
        env = SurvivalMDP(cfg)

        buffer, total_reward, alive_steps, info = collect_trajectory(env, agent, config["horizon"])
        loss_info = agent.update(buffer)

        survived = alive_steps >= config["horizon"] and not info.get("bankrupt", False)
        final_wealth = info.get("raw_wealth", 0.0)
        actions = buffer["actions"]
        c_mean = float(np.mean([a[0] for a in actions])) if actions else 0.0
        a_mean = float(np.mean([a[1] for a in actions])) if actions else 0.0

        row = {
            "episode": ep, "total_reward": total_reward, "alive_steps": alive_steps,
            "final_wealth": final_wealth, "survived": int(survived),
            "consumption_mean": c_mean, "allocation_mean": a_mean,
            "policy_loss": loss_info["policy_loss"],
            "value_loss": loss_info["value_loss"],
            "entropy": loss_info["entropy"],
        }

        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        if survived and alive_steps > best_survival:
            best_survival = alive_steps

        if (ep + 1) % 50 == 0:
            elapsed = time.time() - start_time
            # Rolling mean over last 50
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            recent = rows[-50:]
            avg_surv = np.mean([int(r["survived"]) for r in recent])
            avg_life = np.mean([float(r["alive_steps"]) for r in recent])
            avg_a = np.mean([float(r["allocation_mean"]) for r in recent])
            avg_c = np.mean([float(r["consumption_mean"]) for r in recent])

            print(f"  [{label}] ep {ep+1:>4}/{n_episodes} | "
                  f"surv={avg_surv:.1%} life={avg_life:.0f} "
                  f"a={avg_a:.3f} c={avg_c:.3f} | {elapsed:.0f}s")

    agent.save(os.path.join(save_dir, "final_model.pt"))
    return agent, csv_path


# ── Main ───────────────────────────────────────────────

def main(n_episodes=600, seed=42, death_penalty=-100.0, output_dir=None):
    import torch  # local import to avoid top-level dependency

    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"/home/brucewu/econ_risk_emergence/runs/ablation_{ts}"
    os.makedirs(output_dir, exist_ok=True)

    # Save experiment metadata
    with open(os.path.join(output_dir, "experiment.json"), "w") as f:
        json.dump({
            "experiment": "Absorption State Ablation (Experiment 3)",
            "hypothesis": "WITH absorbing state -> conservative alpha; WITHOUT -> aggressive alpha",
            "n_episodes": n_episodes,
            "seed": seed,
            "death_penalty": death_penalty,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    print("=" * 70)
    print("EXPERIMENT 3: ABSORPTION STATE ABLATION")
    print("=" * 70)
    print(f"  Episodes: {n_episodes}  |  Seed: {seed}  |  Death Penalty: {death_penalty}")
    print(f"  Output:   {output_dir}")
    print()

    # ── Condition A: WITH absorbing state ──
    print("─" * 70)
    print("Condition A: WITH absorbing state (normal Survival MDP)")
    print("─" * 70)
    cfg_with = make_config_with_absorb(seed, death_penalty)
    agent_with, csv_with = train_one_agent(
        cfg_with, n_episodes, "WITH_ABSORB",
        os.path.join(output_dir, "A_with_absorb"),
    )

    # ── Condition B: WITHOUT absorbing state ──
    print(f"\n{'─'*70}")
    print("Condition B: WITHOUT absorbing state (absorption disabled)")
    print("─" * 70)
    cfg_no = make_config_no_absorb(seed, death_penalty)
    agent_no, csv_no = train_one_agent(
        cfg_no, n_episodes, "NO_ABSORB",
        os.path.join(output_dir, "B_no_absorb"),
    )

    # ── Comparison Summary ──
    print(f"\n{'='*70}")
    print("COMPARISON SUMMARY")
    print("=" * 70)

    df_with = pd.read_csv(csv_with)
    df_no = pd.read_csv(csv_no)

    last100_with = df_with.iloc[-100:]
    last100_no = df_no.iloc[-100:]

    print(f"\n{'Metric':<30} {'WITH absorb':>15} {'WITHOUT absorb':>15} {'Delta':>10}")
    print("-" * 70)

    metrics = [
        ("Survival rate (last 100)", "survived", "mean", "{:.1%}"),
        ("Mean alpha (last 100)", "allocation_mean", "mean", "{:.3f}"),
        ("Mean consumption (last 100)", "consumption_mean", "mean", "{:.3f}"),
        ("Mean alive steps (last 100)", "alive_steps", "mean", "{:.0f}"),
        ("Median final wealth (last 100)", "final_wealth", "median", "{:.4f}"),
        ("Mean policy loss (last 100)", "policy_loss", "mean", "{:.3f}"),
    ]

    for name, col, agg, fmt in metrics:
        if agg == "mean":
            v_with = last100_with[col].mean()
            v_no = last100_no[col].mean()
        elif agg == "median":
            v_with = last100_with[col].median()
            v_no = last100_no[col].median()
        delta = v_no - v_with
        print(f"{name:<30} {fmt.format(v_with):>15} {fmt.format(v_no):>15} {delta:>+10.3f}")

    # Key test
    alpha_with = last100_with["allocation_mean"].mean()
    alpha_no = last100_no["allocation_mean"].mean()

    print(f"\n  ★ KEY RESULT:")
    print(f"     Alpha (absorb):  {alpha_with:.3f}")
    print(f"     Alpha (no absorb): {alpha_no:.3f}")
    if alpha_no > alpha_with * 1.2:
        verdict = "HYPOTHESIS CONFIRMED: Without absorption, agent is >20% more aggressive."
    elif alpha_no > alpha_with:
        verdict = "Weak support: no-absorb alpha is higher but not strongly so."
    else:
        verdict = "HYPOTHESIS REJECTED: No-absorb agent is NOT more aggressive."
    print(f"     {verdict}")

    # Save summary
    summary = {
        "with_absorb": {
            "last100_survival_rate": float(last100_with["survived"].mean()),
            "last100_mean_alpha": float(alpha_with),
            "last100_mean_consumption": float(last100_with["consumption_mean"].mean()),
            "last100_mean_alive_steps": float(last100_with["alive_steps"].mean()),
            "last100_median_wealth": float(last100_with["final_wealth"].median()),
        },
        "no_absorb": {
            "last100_survival_rate": float(last100_no["survived"].mean()),
            "last100_mean_alpha": float(alpha_no),
            "last100_mean_consumption": float(last100_no["consumption_mean"].mean()),
            "last100_mean_alive_steps": float(last100_no["alive_steps"].mean()),
            "last100_median_wealth": float(last100_no["final_wealth"].median()),
        },
        "verdict": verdict,
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to {output_dir}/summary.json")
    return output_dir


if __name__ == "__main__":
    import torch
    import pandas as pd

    parser = argparse.ArgumentParser(description="Experiment 3: Absorption State Ablation")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--death-penalty", type=float, default=-100.0)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    main(n_episodes=args.episodes, seed=args.seed,
         death_penalty=args.death_penalty, output_dir=args.output_dir)
