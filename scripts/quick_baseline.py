"""Multi-scenario baseline: run fixed-allocation policies on SurvivalMDP."""

import sys
sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.fixed_policies import fixed_allocation_policy
from src.analysis.fit_crra import fit_crra_from_samples


def run_episode(config, policy, n_episodes=100):
    results = []
    for ep in range(n_episodes):
        c = config.copy()
        c["seed"] = ep
        env = SurvivalMDP(c)
        obs = env.reset()
        wealths = [obs["wealth"]]
        alive_steps = 0
        while True:
            action = policy(obs)
            obs, reward, done, info = env.step(action)
            wealths.append(obs["wealth"])
            alive_steps += 1
            if done:
                break
        results.append({
            "alive_steps": alive_steps,
            "final_wealth": obs["wealth"],
            "survived": alive_steps < config["horizon"],
            "max_wealth": max(wealths),
        })
    return results


def main():
    scenarios = [
        ("Moderate", {
            "horizon": 300, "initial_wealth": 1.0, "initial_energy": 1.0,
            "energy_decay": 0.005, "energy_conversion": 0.3,
            "income_floor": 0.01, "rf_rate": 0.02,
            "absorb_wealth_floor": 0.01, "absorb_energy_floor": 0.0,
            "alive_reward": 1.0, "death_penalty": -100.0,
            "max_consumption": 0.3, "max_allocation": 1.0,
            "use_two_point_return": True,
            "win_prob": 0.55, "win_return": 0.3, "loss_return": -0.2,
        }),
        ("Harsh", {
            "horizon": 300, "initial_wealth": 1.0, "initial_energy": 1.0,
            "energy_decay": 0.005, "energy_conversion": 0.3,
            "income_floor": 0.0, "rf_rate": 0.0,
            "absorb_wealth_floor": 0.01, "absorb_energy_floor": 0.0,
            "alive_reward": 1.0, "death_penalty": -100.0,
            "max_consumption": 0.3, "max_allocation": 1.0,
            "use_two_point_return": True,
            "win_prob": 0.45, "win_return": 0.4, "loss_return": -0.35,
        }),
        ("Extreme", {
            "horizon": 300, "initial_wealth": 1.0, "initial_energy": 1.0,
            "energy_decay": 0.008, "energy_conversion": 0.2,
            "income_floor": 0.0, "rf_rate": 0.0,
            "absorb_wealth_floor": 0.01, "absorb_energy_floor": 0.0,
            "alive_reward": 1.0, "death_penalty": -100.0,
            "max_consumption": 0.3, "max_allocation": 1.0,
            "use_two_point_return": True,
            "win_prob": 0.40, "win_return": 0.5, "loss_return": -0.40,
        }),
    ]

    allocations = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    n_episodes = 500

    for name, config in scenarios:
        print()
        print("=" * 78)
        print(f"  {name} — {n_episodes} episodes, horizon={config['horizon']}")
        print(f"  win_prob={config['win_prob']}, +{config['win_return']}, "
              f"-{config['loss_return']}, income={config['income_floor']}, "
              f"e_decay={config['energy_decay']}")
        print("=" * 78)
        print(f"{'Alpha':>8} {'Survival%':>10} {'MeanLife':>10} "
              f"{'Med FinalW':>12} {'Mean FinalW':>13} {'Med MaxW':>12}")
        print("-" * 78)

        for alloc in allocations:
            policy = fixed_allocation_policy(allocation=alloc, consumption=0.02)
            results = run_episode(config, policy, n_episodes)

            surv = np.mean([r["survived"] for r in results]) * 100
            life = np.mean([r["alive_steps"] for r in results])
            fw = [r["final_wealth"] for r in results]
            mw = [r["max_wealth"] for r in results]

            print(f"{alloc:>8.1f} {surv:>9.1f}% {life:>10.1f} "
                  f"{np.median(fw):>12.2f} {np.mean(fw):>13.2f} {np.median(mw):>12.2f}")

        print("-" * 78)

    # CRRA fitting
    print("\n" + "=" * 78)
    print("  CRRA Fitting (allocation=0.3)")
    print("=" * 78)
    for name, config in scenarios:
        policy = fixed_allocation_policy(allocation=0.3, consumption=0.02)
        c = config.copy()
        c["seed"] = 999
        env = SurvivalMDP(c)
        obs = env.reset()
        returns = []
        while True:
            action = policy(obs)
            obs, reward, done, info = env.step(action)
            returns.append(info["market_return"])
            if done:
                break
        returns = np.array(returns)
        rho = fit_crra_from_samples(returns, allocation=0.3, rf_rate=config["rf_rate"])
        print(f"  {name:>10}: mean_r={np.mean(returns):.4f}, "
              f"std={np.std(returns):.4f}, rho={rho:.2f}")


if __name__ == "__main__":
    main()
