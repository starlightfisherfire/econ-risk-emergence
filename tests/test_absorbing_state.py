"""Tests for absorbing state behavior."""

import pytest
from src.envs.survival_mdp import SurvivalMDP


@pytest.fixture
def config():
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


def test_zero_wealth_triggers_done(config):
    """Very low (zero or negative) wealth should trigger done."""
    env = SurvivalMDP(config)
    env.reset()
    env.wealth = 0.0
    assert env._is_absorbing() is True


def test_zero_energy_triggers_done(config):
    """Very low energy should trigger done."""
    env = SurvivalMDP(config)
    env.reset()
    env.energy = 0.0
    assert env._is_absorbing() is True


def test_negative_wealth_triggers_done(config):
    """Negative wealth should trigger done."""
    env = SurvivalMDP(config)
    env.reset()
    env.wealth = -0.01
    assert env._is_absorbing() is True


def test_disable_absorbing_prevents_done(config):
    """When disable_absorbing_state=True, zero wealth should not trigger done."""
    config = config.copy()
    config["disable_absorbing_state"] = True
    env = SurvivalMDP(config)
    env.reset()
    env.wealth = 0.0
    env.energy = 0.0
    assert env._is_absorbing() is False
