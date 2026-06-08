"""Tests for fixed policy functions."""

import pytest
from src.agents.fixed_policies import fixed_allocation_policy, grid_fixed_policies


def test_fixed_allocation_policy_returns_correct():
    policy = fixed_allocation_policy(0.25, consumption=0.05)
    action = policy({})
    assert action["allocation"] == 0.25
    assert action["consumption"] == 0.05


def test_fixed_allocation_policy_ignores_obs():
    policy = fixed_allocation_policy(0.75)
    action1 = policy({"wealth": 1.0})
    action2 = policy({"wealth": 100.0})
    assert action1["allocation"] == action2["allocation"] == 0.75


def test_grid_fixed_policies():
    policies = grid_fixed_policies([0.0, 0.25, 0.5])
    assert len(policies) == 3
    assert policies[0]({})["allocation"] == 0.0
    assert policies[2]({})["allocation"] == 0.5
