#!/usr/bin/env python3
"""Run spatial market experiment (non-smoke).

Supports multiple configs and ablation runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.envs.spatial_market_env import SpatialMarketEnv
from src.metrics.equilibrium_metrics import compute_market_summary


def run_experiment(
    config_path: str, output_dir: str | None = None, seed: int | None = None,
) -> Path:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if seed is not None:
        config["seed"] = seed

    env = SpatialMarketEnv(config)
    obs = env.reset()

    trade_logs = []
    price_history_A = []
    price_history_B = []
    all_positions = []

    print(f"Running: n_agents={config.get('n_agents')}, "
          f"horizon={config.get('horizon')}, world_size={config.get('world_size')}")

    start = time.time()
    for t in range(config["horizon"]):
        actions = _scripted_arbitrage_actions(env, config)
        obs, rewards, dones, info = env.step(actions)
        trade_logs.extend(info.get("trade_logs", []))
        if info.get("prices_A"):
            price_history_A.extend(info["prices_A"])
        if info.get("prices_B"):
            price_history_B.extend(info["prices_B"])
        all_positions.append(env.positions.copy())

        if (t + 1) % 50 == 0 or t == 0:
            print(f"  step {t + 1}/{config['horizon']} — "
                  f"alive={info.get('alive_count', '?')}, trades={len(trade_logs)}")

    elapsed = time.time() - start

    metrics = compute_market_summary(
        trade_logs=trade_logs, positions=env.positions, alive=env.alive,
        wealths=env.wealths, energies=env.energies,
        price_history_A=price_history_A, price_history_B=price_history_B,
        world_size=config["world_size"],
        good_names=config.get("good_names", ["A", "B"]),
        n_agents=config["n_agents"],
        transaction_cost_mode=config.get("transaction_cost_mode", "linear"),
        kappa=config.get("friction_kappa", 0.1),
        inventories_A=env.inventories_A, inventories_B=env.inventories_B,
    )
    metrics["wall_time_s"] = elapsed

    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"runs/spatial_market_{ts}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    if trade_logs:
        with open(output_dir / "trades.csv", "w", newline="") as f:
            fieldnames = ["t", "buyer", "seller", "good", "clearing_price",
                          "quantity", "distance", "transaction_cost",
                          "bid_price", "ask_price"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(trade_logs)

    _save_csv(output_dir / "prices.csv",
              {"t": list(range(len(price_history_A))),
               "price_A": price_history_A, "price_B": price_history_B})

    pos_data = {"t": [], "agent_id": [], "x": [], "y": []}
    for t_idx, positions in enumerate(all_positions):
        for i in range(len(positions)):
            pos_data["t"].append(t_idx)
            pos_data["agent_id"].append(i)
            pos_data["x"].append(float(positions[i, 0]))
            pos_data["y"].append(float(positions[i, 1]))
    _save_csv(output_dir / "positions.csv", pos_data)

    surv = metrics.get("survival", {})
    with open(output_dir / "README_run.md", "w") as f:
        f.write("# Spatial Market Experiment Run\n\n")
        f.write(f"- Config: {config_path}\n")
        f.write(f"- Agents: {config.get('n_agents')}\n")
        f.write(f"- Horizon: {config.get('horizon')}\n")
        f.write(f"- Trades: {len(trade_logs)}\n")
        f.write(f"- Survival: {surv.get('survival_rate', 'N/A')}\n")
        f.write(f"- Wall time: {elapsed:.1f}s\n")

    print(f"\nDone! Output: {output_dir}")
    print(f"  Time: {elapsed:.1f}s, Trades: {len(trade_logs)}, "
          f"Survival: {surv.get('survival_rate', 'N/A')}")
    return output_dir


def _scripted_arbitrage_actions(env, config):
    n = env.n_agents
    positions = env.positions
    actions = np.zeros((n, env.action_dim), dtype=np.float32)
    world_size = config["world_size"]
    center = np.array([world_size / 2.0, world_size / 2.0], dtype=np.float32)

    for i in range(n):
        if not env.alive[i]:
            continue
        to_center = center - positions[i]
        dist = float(np.linalg.norm(to_center))
        if dist > 0.1:
            speed = 0.1
            actions[i, 0] = np.clip(to_center[0] / dist * speed, -0.2, 0.2)
            actions[i, 1] = np.clip(to_center[1] / dist * speed, -0.2, 0.2)
        actions[i, 2] = 1.0 + 0.1 * (positions[i, 0] / world_size)
        actions[i, 3] = 1.0 + 0.1 * (positions[i, 1] / world_size)
        actions[i, 4] = 0.8 + 0.1 * (1.0 - positions[i, 0] / world_size)
        actions[i, 5] = 0.8 + 0.1 * (1.0 - positions[i, 1] / world_size)
        actions[i, 6] = min(1.0, float(env.inventories_A[i]))
        actions[i, 7] = min(1.0, float(env.inventories_B[i]))
        actions[i, 8] = 1.0
        actions[i, 9] = 1.0
    return actions


def _save_csv(path, data_dict):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(data_dict.keys())
        for row in zip(*data_dict.values()):
            writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    run_experiment(args.config, args.output, args.seed)
