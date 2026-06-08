#!/usr/bin/env python3
"""Spatial Market Smoke Test.

Minimal validation run (< 1 minute on CPU) using configs/spatial_market/smoke.yaml.
Tests: env shape, NaN/Inf, alive mask, scripted arbitrage, metrics computation.
"""

from __future__ import annotations

import sys
import os
import json
import csv
import time
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml, deep_update
from src.envs.spatial_market_env import SpatialMarketEnv
from src.metrics.equilibrium_metrics import (
    compute_price_dispersion,
    check_law_of_one_price_proxy,
    compute_gini,
    compute_survival_welfare,
    compute_market_summary,
)


def make_scripted_arbitrage_actions(
    env: SpatialMarketEnv, rng: np.random.Generator
) -> np.ndarray:
    """Generate scripted arbitrage actions for all agents.

    Simple heuristic:
    - Move toward centre of world to increase meeting probability.
    - Post ask prices proportional to inventory (more inventory → lower ask).
    - Post bid prices proportional to wealth (more wealth → higher bid).
    - Offer to sell half of inventory, buy ~1 unit.
    """
    n = env.n_agents
    acts = np.zeros((n, env.action_dim), dtype=np.float32)

    alive_mask = env.alive

    # Movement: drift toward centre (world_size/2, world_size/2)
    centre = env.world_size / 2.0
    toward_x = centre - env.positions[:, 0]
    toward_y = centre - env.positions[:, 1]
    dist = np.sqrt(toward_x**2 + toward_y**2) + 1e-6
    acts[:, 0] = np.where(alive_mask, toward_x / dist * 0.5, 0.0)
    acts[:, 1] = np.where(alive_mask, toward_y / dist * 0.5, 0.0)

    # Ask prices: lower when you have more inventory (want to sell)
    inv_A_ratio = np.clip(env.inventories_A / 10.0, 0.0, 1.0)
    inv_B_ratio = np.clip(env.inventories_B / 10.0, 0.0, 1.0)
    acts[:, 2] = np.where(alive_mask, 1.0 + rng.uniform(0, 1, n) - 0.5 * inv_A_ratio, 0.0)
    acts[:, 3] = np.where(alive_mask, 1.0 + rng.uniform(0, 1, n) - 0.5 * inv_B_ratio, 0.0)

    # Bid prices: higher when you have more wealth and less inventory
    needs_A = np.clip(1.0 - env.inventories_A / 10.0, 0.0, 1.0)
    needs_B = np.clip(1.0 - env.inventories_B / 10.0, 0.0, 1.0)
    acts[:, 4] = np.where(alive_mask, 0.5 + rng.uniform(0, 1.5, n) * needs_A, 0.0)
    acts[:, 5] = np.where(alive_mask, 0.5 + rng.uniform(0, 1.5, n) * needs_B, 0.0)

    # Sell quantities: half of current inventory
    acts[:, 6] = np.where(alive_mask, env.inventories_A * 0.5, 0.0)
    acts[:, 7] = np.where(alive_mask, env.inventories_B * 0.5, 0.0)

    # Buy quantities: small amount
    acts[:, 8] = np.where(alive_mask & (env.inventories_A < 2.0), 1.0, 0.0)
    acts[:, 9] = np.where(alive_mask & (env.inventories_B < 2.0), 1.0, 0.0)

    return acts


def check_shape(obj, expected_shape, name: str) -> bool:
    """Check if array has expected shape."""
    actual = np.array(obj).shape
    ok = actual == expected_shape
    if not ok:
        print(f"  FAIL {name}: expected shape {expected_shape}, got {actual}")
    else:
        print(f"  OK   {name}: shape {actual}")
    return ok


def check_no_nan_inf(arr: np.ndarray, name: str) -> bool:
    """Check array has no NaN or Inf."""
    has_nan = np.any(np.isnan(arr))
    has_inf = np.any(np.isinf(arr))
    ok = not has_nan and not has_inf
    if not ok:
        print(f"  FAIL {name}: NaN={has_nan}, Inf={has_inf}")
    else:
        print(f"  OK   {name}: no NaN/Inf")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Spatial Market Smoke Test")
    parser.add_argument("--config", type=str, default="configs/spatial_market/smoke.yaml",
                        help="Path to smoke config YAML")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        print(f"ERROR: Config not found: {config_path}")
        sys.exit(1)

    config = load_yaml(str(config_path))
    config["seed"] = args.seed

    n_agents = int(config.get("n_agents", 16))
    horizon = int(config.get("horizon", 50))
    world_size = float(config.get("world_size", 5.0))

    print("=" * 60)
    print("Spatial Market — Smoke Test")
    print(f"Config: {args.config}")
    print(f"n_agents={n_agents}, horizon={horizon}, world_size={world_size}")
    print("=" * 60)

    tests_passed = 0
    tests_total = 0

    # ============================================================
    # Test 1: Environment reset returns valid shapes
    # ============================================================
    print("\n--- Test 1: Environment reset shape ---")
    tests_total += 1
    env = SpatialMarketEnv(config)
    obs = env.reset(seed=42)
    if check_shape(obs, (n_agents, env.obs_dim), "obs") and check_shape(env.positions, (n_agents, 2), "positions"):
        tests_passed += 1

    # ============================================================
    # Test 2: Environment step no NaN/Inf
    # ============================================================
    print("\n--- Test 2: Environment step NaN/Inf ---")
    tests_total += 1
    rng = np.random.default_rng(args.seed)
    actions = make_scripted_arbitrage_actions(env, rng)
    obs2, rewards, dones, info = env.step(actions)

    all_ok = True
    all_ok &= check_no_nan_inf(obs2, "obs after step")
    all_ok &= check_no_nan_inf(rewards, "rewards")
    all_ok &= check_no_nan_inf(env.positions, "positions after step")
    all_ok &= check_no_nan_inf(env.wealths, "wealths after step")
    all_ok &= check_no_nan_inf(env.energies, "energies after step")
    if all_ok:
        tests_passed += 1

    # ============================================================
    # Test 3: Alive mask correctly updated (forced death)
    # ============================================================
    print("\n--- Test 3: Alive mask update ---")
    tests_total += 1
    env2 = SpatialMarketEnv(config)
    env2.reset(seed=42)

    # Force one agent to have very low energy
    env2.energies[0] = -100.0

    rng2 = np.random.default_rng(args.seed)
    actions2 = make_scripted_arbitrage_actions(env2, rng2)
    obs_r, rewards_r, dones_r, info_r = env2.step(actions2)

    agent0_dead = not env2.alive[0]
    if agent0_dead:
        print(f"  OK   Agent 0 correctly dead (energy below 0)")
        tests_passed += 1
    else:
        print(f"  FAIL Agent 0 should be dead but is alive (energy={env2.energies[0]:.3f})")

    # ============================================================
    # Test 4: Wealth consistency (no negative wealth for alive agents)
    # ============================================================
    print("\n--- Test 4: Wealth non-negative ---")
    tests_total += 1
    env3 = SpatialMarketEnv(config)
    env3.reset(seed=42)
    rng3 = np.random.default_rng(args.seed + 1)

    alive_agents_had_negative = False
    for step_idx in range(horizon):
        actions3 = make_scripted_arbitrage_actions(env3, rng3)
        obs3, _, dones3, _ = env3.step(actions3)
        if np.any(env3.wealths[env3.alive] < 0):
            alive_agents_had_negative = True
            break
        if not np.any(env3.alive):
            break

    if not alive_agents_had_negative:
        print(f"  OK   No negative wealth for alive agents across {step_idx+1} steps")
        tests_passed += 1
    else:
        print(f"  FAIL Negative wealth detected for alive agents")

    # ============================================================
    # Test 5: Full rollout and metrics computation
    # ============================================================
    print("\n--- Test 5: Full rollout + metrics ---")
    tests_total += 1
    env4 = SpatialMarketEnv(config)
    env4.reset(seed=42)
    rng4 = np.random.default_rng(args.seed + 2)

    all_prices_A = []
    all_prices_B = []
    all_trade_logs = []

    for step_idx in range(horizon):
        if not np.any(env4.alive):
            break
        actions4 = make_scripted_arbitrage_actions(env4, rng4)
        obs4, _, dones4, info4 = env4.step(actions4)

        all_prices_A.extend(info4.get("prices_A", []))
        all_prices_B.extend(info4.get("prices_B", []))
        all_trade_logs.extend(info4.get("trade_logs", []))

    # Compute summary
    summary = compute_market_summary(
        trade_logs=all_trade_logs,
        positions=env4.positions,
        alive=env4.alive,
        wealths=env4.wealths,
        energies=env4.energies,
        price_history_A=all_prices_A,
        price_history_B=all_prices_B,
        world_size=env4.world_size,
        good_names=env4.good_names,
        n_agents=env4.n_agents,
        transaction_cost_mode=env4.transaction_cost_mode,
        kappa=env4.friction_kappa,
    )

    # Check nested summary structure
    try:
        n_trades = summary["liquidity"]["n_trades"]
        survival_rate = summary["survival"]["survival_rate"]
        mean_wealth = summary["survival"]["mean_wealth"]
        gini_wealth = summary["inequality"]["gini_wealth"]
        n_clusters = summary["spatial"]["n_clusters"]
        mean_degree = summary["network"]["mean_degree"]
        print(f"  OK   All required metrics computed")
        print(f"       n_trades={n_trades}, survival_rate={survival_rate:.3f}")
        print(f"       gini_wealth={gini_wealth:.3f}, n_clusters={n_clusters}")
        tests_passed += 1
    except (KeyError, TypeError) as e:
        print(f"  FAIL Missing metrics: {e}")

    # ============================================================
    # Test 6: Transaction costs are non-negative
    # ============================================================
    print("\n--- Test 6: Transaction costs non-negative ---")
    tests_total += 1
    any_negative_cost = False
    for tl in all_trade_logs:
        tc = tl.get("transaction_cost", 0.0)
        if tc < 0:
            any_negative_cost = True
            break

    if not any_negative_cost:
        print(f"  OK   All {len(all_trade_logs)} trades have non-negative transaction costs")
        tests_passed += 1
    else:
        print(f"  FAIL Negative transaction cost detected")

    # ============================================================
    # Write output directory
    # ============================================================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "runs" / f"spatial_market_smoke_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # config.yaml
    import yaml
    with open(output_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    # metrics.json
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # trades.csv
    with open(output_dir / "trades.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "buyer", "seller", "good", "clearing_price", "quantity",
            "distance", "transaction_cost", "bid_price", "ask_price", "t",
        ])
        for tl in all_trade_logs:
            writer.writerow([
                tl.get("buyer", ""), tl.get("seller", ""),
                tl.get("good", ""), tl.get("clearing_price", ""),
                tl.get("quantity", ""), tl.get("distance", ""),
                tl.get("transaction_cost", ""), tl.get("bid_price", ""),
                tl.get("ask_price", ""), tl.get("t", ""),
            ])

    # prices.csv
    with open(output_dir / "prices.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "good", "price"])
        max_len = max(len(all_prices_A), len(all_prices_B))
        for i in range(max_len):
            if i < len(all_prices_A):
                writer.writerow([i, "A", all_prices_A[i]])
            if i < len(all_prices_B):
                writer.writerow([i, "B", all_prices_B[i]])

    # positions.csv
    with open(output_dir / "positions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent_id", "x", "y", "wealth", "energy", "inventory_A", "inventory_B", "alive"])
        for i in range(n_agents):
            writer.writerow([
                i, env4.positions[i, 0], env4.positions[i, 1],
                env4.wealths[i], env4.energies[i],
                env4.inventories_A[i], env4.inventories_B[i],
                int(env4.alive[i]),
            ])

    # README_run.md
    readme = f"""# Spatial Market Smoke Test — {timestamp}

## Configuration
- Config: {args.config}
- n_agents: {n_agents}
- horizon: {horizon}
- world_size: {world_size}
- seed: {args.seed}

## Results
- Tests passed: {tests_passed}/{tests_total}
- Steps completed: {env4.step_count}
- Trades executed: {len(all_trade_logs)}
- Alive at end: {int(np.sum(env4.alive))}/{n_agents}
- Mean wealth: {summary.get('survival', {}).get('mean_wealth', 0):.3f}
- Survival rate: {summary.get('survival', {}).get('survival_rate', 0):.3f}
- Gini wealth: {summary.get('inequality', {}).get('gini_wealth', 0):.3f}

## Commands
```
python scripts/run_spatial_market_smoke.py --config configs/spatial_market/smoke.yaml
```
"""
    with open(output_dir / "README_run.md", "w") as f:
        f.write(readme)

    print(f"\nOutput written to: {output_dir}")
    print(f"  - config.yaml, metrics.json, trades.csv, prices.csv, positions.csv, README_run.md")

    # ============================================================
    # Final report
    # ============================================================
    print("\n" + "=" * 60)
    print(f"SMOKE TEST: {tests_passed}/{tests_total} passed")
    if tests_passed == tests_total:
        print("ALL CHECKS PASSED ✓")
    else:
        print(f"{tests_total - tests_passed} FAILURES ✗")
    print("=" * 60)

    return tests_passed == tests_total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
