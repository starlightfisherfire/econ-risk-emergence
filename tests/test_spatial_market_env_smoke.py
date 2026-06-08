"""Smoke tests for SpatialMarketEnv."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
import yaml

from src.envs.spatial_market_env import SpatialMarketEnv


@pytest.fixture
def base_config() -> dict:
    return {
        "n_agents": 16,
        "world_size": 5.0,
        "horizon": 50,
        "observation_radius": 2.0,
        "max_trade_radius": 1.5,
        "movement_cost": 0.01,
        "friction_kappa": 0.1,
        "transaction_cost_mode": "linear",
        "initial_wealth": 10.0,
        "initial_energy": 5.0,
        "initial_inventory_A": 5.0,
        "initial_inventory_B": 5.0,
        "basic_metabolism": 0.05,
        "bankruptcy_threshold": 0.01,
        "energy_decay": 0.02,
        "n_goods": 2,
        "good_names": ["A", "B"],
        "seed": 0,
    }


def test_reset_shape(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    obs = env.reset()
    assert obs.shape == (16, env.obs_dim)
    assert env.positions.shape == (16, 2)
    assert np.all(env.alive)
    # Wealth has variance from initial_wealth_std; check mean is close
    assert abs(np.mean(env.wealths) - base_config["initial_wealth"]) < 2.0
    assert np.all(env.wealths > 0)


def test_reset_seed_reproducibility(base_config: dict) -> None:
    env_a = SpatialMarketEnv(base_config)
    obs_a = env_a.reset(seed=123)

    env_b = SpatialMarketEnv(base_config)
    obs_b = env_b.reset(seed=123)

    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(env_a.positions, env_b.positions)


def test_step_no_nan(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()
    actions = np.zeros((16, env.action_dim), dtype=np.float32)
    obs, rewards, dones, info = env.step(actions)
    assert not np.any(np.isnan(obs))
    assert not np.any(np.isinf(obs))
    assert not np.any(np.isnan(env.wealths))
    assert not np.any(np.isnan(env.energies))
    assert not np.any(np.isnan(env.inventories_A))
    assert not np.any(np.isnan(env.inventories_B))


def test_step_with_random_actions(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()

    for t in range(50):
        rng = np.random.default_rng(t)
        actions = rng.normal(0, 0.1, size=(16, env.action_dim)).astype(np.float32)
        actions[:, 2:6] = np.abs(actions[:, 2:6]) + 0.1
        actions[:, 6:10] = np.abs(actions[:, 6:10])

        obs, rewards, dones, info = env.step(actions)

        assert not np.any(np.isnan(obs)), f"NaN at t={t}"
        assert not np.any(np.isnan(rewards)), f"NaN rew at t={t}"


def test_positions_within_world(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()

    for t in range(20):
        actions = np.random.randn(16, env.action_dim).astype(np.float32) * 2.0
        actions[:, 2:6] = np.abs(actions[:, 2:6]) + 0.1
        actions[:, 6:10] = np.abs(actions[:, 6:10])
        env.step(actions)

        assert np.all(env.positions >= 0.0), f"Negative position at t={t}"
        assert np.all(env.positions <= base_config["world_size"]), f"OOB position at t={t}"


def test_trades_within_radius(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()

    max_radius = base_config["max_trade_radius"]
    trade_logs = []

    for t in range(50):
        rng = np.random.default_rng(t)
        actions = rng.normal(0, 0.1, size=(16, env.action_dim)).astype(np.float32)
        actions[:, 2:6] = np.abs(actions[:, 2:6]) + 0.5
        actions[:, 6:10] = np.abs(actions[:, 6:10]) * 0.3
        obs, rewards, dones, info = env.step(actions)
        trade_logs.extend(info.get("trade_logs", []))

    for tl in trade_logs:
        assert tl["distance"] <= max_radius + 1e-6, (
            f"Trade distance {tl['distance']} exceeds max_radius {max_radius}"
        )


def test_wealth_inventory_conservation(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()

    initial_total = (
        float(np.sum(env.wealths)) +
        float(np.sum(env.inventories_A)) +
        float(np.sum(env.inventories_B))
    )

    for t in range(20):
        rng = np.random.default_rng(t)
        actions = np.zeros((16, env.action_dim), dtype=np.float32)
        for i in range(16):
            actions[i, 2:6] = np.abs(rng.normal(0, 0.5, 4))
            actions[i, 6:10] = np.abs(rng.normal(0, 0.3, 4))
        obs, rewards, dones, info = env.step(actions)

    final_total = (
        float(np.sum(env.wealths)) +
        float(np.sum(env.inventories_A)) +
        float(np.sum(env.inventories_B))
    )

    assert final_total <= initial_total + 1.0, (
        f"Conservation violated: {initial_total:.2f} -> {final_total:.2f}"
    )


def test_transaction_cost_nonnegative() -> None:
    from src.markets.transaction_costs import compute_transaction_cost

    for d in [0.0, 0.5, 1.0, 5.0]:
        for mode in ["linear", "convex"]:
            for kappa in [0.0, 0.1, 1.0]:
                c = compute_transaction_cost(d, kappa, mode)
                assert c >= 0.0, f"Negative cost: {c} for d={d}, mode={mode}, kappa={kappa}"

    assert compute_transaction_cost(0.0, 0.5, "linear") == 0.0
    assert compute_transaction_cost(0.0, 0.5, "convex") == 0.0


def test_transaction_cost_monotonic() -> None:
    from src.markets.transaction_costs import compute_transaction_cost

    d1, d2 = 0.5, 2.0
    for mode in ["linear", "convex"]:
        c1 = compute_transaction_cost(d1, 0.1, mode)
        c2 = compute_transaction_cost(d2, 0.1, mode)
        assert c2 >= c1, f"Cost not monotonic: c({d1})={c1}, c({d2})={c2}, mode={mode}"


def test_price_metrics_computable(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()
    prices_A: list[float] = []
    prices_B: list[float] = []

    for t in range(10):
        rng = np.random.default_rng(t)
        actions = rng.normal(0, 0.1, size=(16, env.action_dim)).astype(np.float32)
        actions[:, 2:6] = np.abs(actions[:, 2:6]) + 0.5
        obs, rewards, dones, info = env.step(actions)
        if info.get("prices_A"):
            prices_A.extend(info["prices_A"])
        if info.get("prices_B"):
            prices_B.extend(info["prices_B"])

    from src.metrics.market_metrics import compute_price_statistics

    if prices_A:
        stats = compute_price_statistics(prices_A)
        assert "mean" in stats
        assert "variance" in stats
        assert "cv" in stats
        assert stats["mean"] > 0
    if prices_B:
        stats = compute_price_statistics(prices_B)
        assert "mean" in stats


def test_spatial_metrics_computable(base_config: dict) -> None:
    env = SpatialMarketEnv(base_config)
    env.reset()

    from src.metrics.spatial_metrics import (
        compute_density_grid,
        compute_nearest_neighbor_clustering,
    )

    grid = compute_density_grid(env.positions, base_config["world_size"])
    assert grid.shape == (10, 10)
    assert np.sum(grid) == base_config["n_agents"]

    n_clusters, sizes = compute_nearest_neighbor_clustering(env.positions)
    assert n_clusters >= 1
    assert sum(sizes) == base_config["n_agents"]


def test_market_summary_computable(base_config: dict) -> None:
    from src.metrics.equilibrium_metrics import compute_market_summary

    env = SpatialMarketEnv(base_config)
    env.reset()
    env.step(np.zeros((16, env.action_dim), dtype=np.float32))

    summary = compute_market_summary(
        trade_logs=[],
        positions=env.positions,
        alive=env.alive,
        wealths=env.wealths,
        energies=env.energies,
        price_history_A=[],
        price_history_B=[],
        world_size=base_config["world_size"],
        good_names=["A", "B"],
        n_agents=16,
    )
    assert "liquidity" in summary
    assert "spatial" in summary
    assert "prices" in summary
    assert "survival" in summary
    assert "network" in summary
    assert "meta" in summary
    assert summary["liquidity"]["n_trades"] == 0
    assert "survival_rate" in summary["survival"]


def test_ablation_configs_loadable() -> None:
    configs_dir = Path(__file__).parent.parent / "configs" / "spatial_market"
    for cfg_name in [
        "smoke", "base",
        "ablation_zero_friction", "ablation_global_matching",
        "ablation_no_mobility", "ablation_random_agents",
    ]:
        cfg_path = configs_dir / f"{cfg_name}.yaml"
        if cfg_path.exists():
            with open(cfg_path) as f:
                config = yaml.safe_load(f)
            assert isinstance(config, dict), f"Config {cfg_name} is not a dict"
