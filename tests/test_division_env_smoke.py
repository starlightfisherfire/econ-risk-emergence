"""Smoke tests for DivisionOfLaborEnv."""

import pytest
import numpy as np
from src.envs.division_of_labor_env import DivisionOfLaborEnv
from src.agents.conditioned_policy import RandomPolicy, TraitConditionedPolicy


@pytest.fixture
def env_config():
    return {
        "n_agents": 8,
        "horizon": 50,
        "trait_dim": 2,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "initial_inventory_A": 0.0,
        "initial_inventory_B": 0.0,
        "productivity_A": 1.0,
        "productivity_B": 1.0,
        "skill_baseline": 0.2,
        "skill_direction_A": [1.0, 0.0],
        "skill_direction_B": [0.0, 1.0],
        "skill_scale": 0.5,
        "basic_metabolism": 0.05,
        "bankruptcy_threshold": 0.01,
        "energy_decay": 0.02,
        "energy_conversion_consumption": 0.3,
        "energy_cap": 1.0,
        "switch_cost": 0.1,
        "cognitive_load_penalty": 0.0,
        "alive_reward": 1.0,
        "death_penalty": -10.0,
        "reward_mode": "individual_survival",
        "seed": 42,
    }


@pytest.fixture
def env(env_config):
    return DivisionOfLaborEnv(env_config)


class TestDivisionOfLaborEnv:
    """Core environment tests."""

    def test_reset_shape(self, env, env_config):
        obs = env.reset(seed=42)
        expected_obs_dim = 4 + env_config["trait_dim"] + 2
        assert obs.shape == (env_config["n_agents"], expected_obs_dim), \
            f"Expected ({env_config['n_agents']}, {expected_obs_dim}), got {obs.shape}"

    def test_reset_alive_all(self, env):
        env.reset(seed=42)
        assert np.all(env.alive), "All agents should be alive after reset"

    def test_step_no_nan_inf(self, env):
        env.reset(seed=42)
        policy = RandomPolicy(act_dim=4, seed=42)
        alive = env.get_alive_mask()
        actions = policy.select_actions(env._get_obs(), env.traits, alive)
        obs, rewards, dones, info = env.step(actions)

        assert not np.any(np.isnan(obs)), "Observation contains NaN"
        assert not np.any(np.isinf(obs)), "Observation contains Inf"
        assert not np.any(np.isnan(rewards)), "Rewards contain NaN"
        assert not np.any(np.isinf(rewards)), "Rewards contain Inf"

    def test_alive_mask_energy_death(self, env):
        env.reset(seed=42)
        env.energy[0] = -100.0  # Force agent 0 to die (well below zero)

        policy = RandomPolicy(act_dim=4, seed=42)
        alive = env.get_alive_mask()
        actions = policy.select_actions(env._get_obs(), env.traits, alive)
        env.step(actions)

        assert not env.alive[0], "Agent with very negative energy should be dead"

    def test_alive_mask_wealth_death(self, env):
        env.reset(seed=42)
        # Wealth is computed from energy+inventory each step.
        # Force death: set both energy and inventory very negative so wealth clips to 0.
        env.energy[1] = -100.0
        env.inventory_A[1] = -100.0
        env.inventory_B[1] = -100.0

        policy = RandomPolicy(act_dim=4, seed=42)
        alive = env.get_alive_mask()
        actions = policy.select_actions(env._get_obs(), env.traits, alive)
        env.step(actions)

        assert not env.alive[1], "Agent with depleted resources should be dead"

    def test_traits_frozen_during_steps(self, env):
        env.reset(seed=42)
        traits_before = env.copy_traits()

        policy = RandomPolicy(act_dim=4, seed=42)
        alive = env.get_alive_mask()

        for _ in range(10):
            actions = policy.select_actions(env._get_obs(), env.traits, alive)
            env.step(actions)
            alive = env.get_alive_mask()
            if not np.any(alive):
                break

        traits_after = env.copy_traits()
        assert np.allclose(traits_before, traits_after), \
            "Traits should not change during inner steps"

    def test_trait_dim_zero(self):
        config = {
            "n_agents": 4,
            "horizon": 20,
            "trait_dim": 0,
            "seed": 42,
        }
        env0 = DivisionOfLaborEnv(config)
        obs = env0.reset(seed=42)
        assert obs.shape == (4, 4 + 1 + 2), f"Zero-trait obs shape wrong: {obs.shape}"

        # Skills should all be baseline (config default is 0.3, but env uses config default 0.3 if not specified)
        skill_A, skill_B = env0.skill_A, env0.skill_B
        # When trait_dim=0, skill = skill_baseline from config (default 0.3 for the class, but test config doesn't specify)
        assert np.allclose(skill_A, skill_A[0]), "All skill_A should be equal"
        assert np.allclose(skill_B, skill_B[0]), "All skill_B should be equal"

    def test_horizon_termination(self, env):
        env.reset(seed=42)
        policy = RandomPolicy(act_dim=4, seed=42)
        alive = env.get_alive_mask()

        for _ in range(env.horizon + 1):
            actions = policy.select_actions(env._get_obs(), env.traits, alive)
            _, _, dones, info = env.step(actions)
            alive = env.get_alive_mask()
            if info["episode_done"]:
                break

        assert info["episode_done"], "Should terminate at horizon"

    def test_group_reward_mode(self):
        config = {
            "n_agents": 4,
            "horizon": 10,
            "trait_dim": 2,
            "seed": 42,
            "reward_mode": "group_survival_productivity",
        }
        env_g = DivisionOfLaborEnv(config)
        env_g.reset(seed=42)

        policy = RandomPolicy(act_dim=4, seed=42)
        alive = env_g.get_alive_mask()
        actions = policy.select_actions(env_g._get_obs(), env_g.traits, alive)
        _, rewards, _, _ = env_g.step(actions)

        # Group reward should include bonus terms
        assert np.all(np.isfinite(rewards)), "Group rewards should be finite"
        # At least some rewards should differ from individual mode
        # (Not a strong test, just checking it runs)

    def test_obs_contains_required_fields(self, env):
        obs = env.reset(seed=42)
        # obs columns: log_wealth, energy, inv_A, inv_B, trait_0, trait_1, step_norm, last_task
        assert obs.shape[1] >= 7, f"Obs should have at least 7 columns, got {obs.shape[1]}"

        # Check log_wealth is finite
        assert np.all(np.isfinite(obs[:, 0])), "log_wealth should be finite"

        # Check energy in range
        assert np.all(obs[:, 1] >= 0), "Energy should be >= 0"
        assert np.all(obs[:, 1] <= 1.0), "Energy should be <= cap"

    def test_skill_computation(self, env):
        env.reset(seed=42)
        # skill_A should correlate with trait[0], skill_B with trait[1]
        # Given baseline=0.2, scale=0.5, direction A=[1,0], B=[0,1]
        for i in range(env.n_agents):
            expected_A = 0.2 + 0.5 * env.traits[i, 0]
            expected_B = 0.2 + 0.5 * env.traits[i, 1]
            assert abs(env.skill_A[i] - expected_A) < 0.01, \
                f"Agent {i}: skill_A {env.skill_A[i]:.3f} != expected {expected_A:.3f}"
            assert abs(env.skill_B[i] - expected_B) < 0.01, \
                f"Agent {i}: skill_B {env.skill_B[i]:.3f} != expected {expected_B:.3f}"
