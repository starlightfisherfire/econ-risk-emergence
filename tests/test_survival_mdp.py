"""Tests for SurvivalMDP environment."""

import pytest
from src.envs.survival_mdp import SurvivalMDP


@pytest.fixture
def base_config():
    return {
        "seed": 42,
        "horizon": 50,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.01,
        "energy_conversion": 0.5,
        "income_floor": 0.0,
        "rf_rate": 0.0,
        "absorb_wealth_floor": 0.0,
        "absorb_energy_floor": 0.0,
        "alive_reward": 1.0,
        "death_penalty": -100.0,
        "max_consumption": 0.5,
        "max_allocation": 1.0,
        "use_two_point_return": True,
        "win_prob": 0.5,
        "win_return": 0.5,
        "loss_return": -0.4,
    }


def test_reset_returns_dict(base_config):
    env = SurvivalMDP(base_config)
    obs = env.reset()
    assert isinstance(obs, dict)


def test_obs_has_wealth(base_config):
    env = SurvivalMDP(base_config)
    obs = env.reset()
    assert "wealth" in obs
    assert "energy" in obs
    assert "signal" in obs


def test_step_returns_tuple(base_config):
    env = SurvivalMDP(base_config)
    env.reset()
    action = {"consumption": 0.0, "allocation": 0.25}
    obs, reward, done, info = env.step(action)
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)


def test_step_with_tuple_action(base_config):
    env = SurvivalMDP(base_config)
    env.reset()
    obs, reward, done, info = env.step((0.0, 0.25))
    assert isinstance(obs, dict)
    assert info["allocation"] == 0.25


def test_step_with_list_action(base_config):
    env = SurvivalMDP(base_config)
    env.reset()
    obs, reward, done, info = env.step([0.1, 0.5])
    assert isinstance(obs, dict)
    assert info["consumption"] == 0.1
    assert info["allocation"] == 0.5


def test_info_has_required_keys(base_config):
    env = SurvivalMDP(base_config)
    env.reset()
    _, _, _, info = env.step({"consumption": 0.1, "allocation": 0.5})
    assert "raw_wealth" in info
    assert "raw_energy" in info
    assert "market_return" in info
    assert "allocation" in info
    assert "consumption" in info
    assert "bankrupt" in info
    assert "dead_energy" in info


def test_step_count_increments(base_config):
    env = SurvivalMDP(base_config)
    env.reset()
    assert env.step_count == 0
    env.step((0.0, 0.0))
    assert env.step_count == 1
    env.step((0.0, 0.0))
    assert env.step_count == 2
