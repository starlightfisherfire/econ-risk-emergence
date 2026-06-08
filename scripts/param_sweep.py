"""Parameter sweep: find the critical zone where some strategies survive, some die.

All results saved to runs/param_sweep_YYYYMMDD_HHMMSS.csv
"""

import sys, os, json, csv
from datetime import datetime

sys.path.insert(0, "/home/brucewu/econ_risk_emergence")

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.fixed_policies import fixed_allocation_policy


def run_episode(config, policy, n_steps):
    """Run one episode, return detailed trajectory data."""
    env = SurvivalMDP(config)
    obs = env.reset()

    wealths = [obs["wealth"]]
    energies = [obs["energy"]]
    returns_list = []
    consumptions = []
    allocations_list = []

    alive_steps = 0
    while True:
        action = policy(obs)
        obs, reward, done, info = env.step(action)
        wealths.append(obs["wealth"])
        energies.append(obs["energy"])
        returns_list.append(info["market_return"])
        consumptions.append(info["consumption"])
        allocations_list.append(info["allocation"])
        alive_steps += 1
        if done:
            break

    # survived = not (hit absorbing before horizon)
    hit_floor = info.get("bankrupt", False) or info.get("dead_energy", False)
    survived = not hit_floor  # lived to horizon without hitting floor

    return {
        "alive_steps": alive_steps,
        "final_wealth": obs["wealth"],
        "final_energy": obs["energy"],
        "survived": survived,
        "max_wealth": max(wealths),
        "min_wealth": min(wealths),
        "mean_return": float(np.mean(returns_list)),
        "std_return": float(np.std(returns_list)),
        "hit_bankrupt": info.get("bankrupt", False),
        "hit_energy_death": info.get("dead_energy", False),
    }


def sweep(config, allocations, consumption_rates, n_episodes=300):
    """Run full sweep, return list of result dicts."""
    all_results = []
    total = len(allocations) * len(consumption_rates)
    done_count = 0

    for alpha in allocations:
        for c_rate in consumption_rates:
            policy = fixed_allocation_policy(allocation=alpha, consumption=c_rate)
            results = []
            for ep in range(n_episodes):
                c = config.copy()
                c["seed"] = ep
                r = run_episode(c, policy, config["horizon"])
                r["alpha"] = alpha
                r["consumption_rate"] = c_rate
                r["episode"] = ep
                results.append(r)

            surv = np.mean([r["survived"] for r in results])
            mean_life = np.mean([r["alive_steps"] for r in results])
            final_ws = [r["final_wealth"] for r in results]

            summary = {
                "alpha": alpha,
                "consumption_rate": c_rate,
                "survival_rate": float(surv),
                "mean_life": float(mean_life),
                "median_final_w": float(np.median(final_ws)),
                "mean_final_w": float(np.mean(final_ws)),
            }
            all_results.append(summary)
            done_count += 1

            print(f"  [{done_count}/{total}] alpha={alpha:.2f} c={c_rate:.3f} "
                  f"surv={surv*100:.1f}% life={mean_life:.0f} medW={np.median(final_ws):.4f}")

            # Save raw episode data
            yield results, summary


def main():
    # ── Base config: Harsh but with tiny income to create critical zone ──
    base_config = {
        "horizon": 500,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.0,
        "rf_rate": 0.0,
        "absorb_wealth_floor": 0.01,
        "absorb_energy_floor": 0.0,
        "alive_reward": 1.0,
        "death_penalty": -100.0,
        "max_consumption": 0.5,
        "max_allocation": 1.0,
        "use_two_point_return": True,
    }

    # ── Parameter grid ──
    scenarios = [
        # name, win_prob, win_return, loss_return, income_floor, energy_conv
        ("S1_near_fair",     0.48, 0.35, -0.30, 0.005, 0.30),
        ("S2_slight_neg",    0.46, 0.35, -0.30, 0.005, 0.30),
        ("S3_neg_drift",     0.44, 0.40, -0.35, 0.005, 0.25),
        ("S4_deep_neg",      0.42, 0.40, -0.35, 0.003, 0.20),
        ("S5_high_vol",      0.46, 0.50, -0.45, 0.005, 0.30),
    ]

    allocations = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    consumption_rates = [0.0, 0.01, 0.02, 0.05]
    n_episodes = 300

    # ── Output dir ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"/home/brucewu/econ_risk_emergence/runs/sweep_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    # ── Save config ──
    meta = {
        "base_config": base_config,
        "scenarios": [
            {"name": n, "win_prob": wp, "win_return": wr, "loss_return": lr,
             "income_floor": inc, "energy_conversion": ec}
            for n, wp, wr, lr, inc, ec in scenarios
        ],
        "allocations": allocations,
        "consumption_rates": consumption_rates,
        "n_episodes": n_episodes,
        "timestamp": ts,
    }
    with open(f"{out_dir}/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── CSV for all summary results ──
    summary_csv = f"{out_dir}/summary.csv"
    summary_fields = ["scenario", "alpha", "consumption_rate", "survival_rate",
                      "mean_life", "median_final_w", "mean_final_w"]

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()

    # ── Run sweep ──
    for scenario_name, wp, wr, lr, inc, ec in scenarios:
        config = base_config.copy()
        config.update({
            "win_prob": wp,
            "win_return": wr,
            "loss_return": lr,
            "income_floor": inc,
            "energy_conversion": ec,
        })

        print(f"\n{'='*60}")
        print(f"  {scenario_name}")
        print(f"  win_prob={wp}, +{wr}, -{lr}, income={inc}, e_conv={ec}")
        print(f"{'='*60}")

        # Per-scenario raw CSV
        raw_csv = f"{out_dir}/{scenario_name}_raw.csv"
        raw_fields = ["episode", "alpha", "consumption_rate", "alive_steps",
                      "final_wealth", "final_energy", "survived",
                      "max_wealth", "min_wealth", "mean_return", "std_return",
                      "hit_bankrupt", "hit_energy_death"]

        with open(raw_csv, "w", newline="") as rf:
            raw_writer = csv.DictWriter(rf, fieldnames=raw_fields)
            raw_writer.writeheader()

        for results, summary in sweep(config, allocations, consumption_rates, n_episodes):
            summary["scenario"] = scenario_name

            # Append summary
            with open(summary_csv, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=summary_fields)
                writer.writerow(summary)

            # Append raw
            with open(raw_csv, "a", newline="") as rf:
                raw_writer = csv.DictWriter(rf, fieldnames=raw_fields)
                for r in results:
                    raw_writer.writerow(r)

    # ── Final table ──
    print(f"\n{'='*78}")
    print(f"  RESULTS SAVED TO: {out_dir}/")
    print(f"  summary.csv — {len(scenarios) * len(allocations) * len(consumption_rates)} rows")
    print(f"  *_raw.csv — {n_episodes} rows each")
    print(f"{'='*78}")

    # Print survival matrix for each scenario
    print(f"\n{'='*78}")
    print("  SURVIVAL RATE MATRIX (consumption=0.02)")
    print(f"{'='*78}")
    print(f"{'Scenario':<18}", end="")
    for a in allocations:
        print(f"{a:>7.1f}", end="")
    print()
    print("-" * 78)

    # Re-read summary to print
    with open(summary_csv) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for scenario_name, *_ in scenarios:
        print(f"{scenario_name:<18}", end="")
        for a in allocations:
            match = [r for r in rows
                     if r["scenario"] == scenario_name
                     and float(r["alpha"]) == a
                     and float(r["consumption_rate"]) == 0.02]
            if match:
                surv = float(match[0]["survival_rate"]) * 100
                print(f"{surv:>6.1f}%", end="")
            else:
                print(f"{'--':>7}", end="")
        print()


if __name__ == "__main__":
    main()
