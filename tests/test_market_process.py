"""Tests for market process functions."""

import numpy as np
import pytest
from src.envs.market_process import two_point_return, gaussian_return, sample_market_return


def test_two_point_return_returns_valid():
    rng = np.random.default_rng(42)
    values = {two_point_return(rng) for _ in range(100)}
    assert 0.5 in values
    assert -0.4 in values


def test_gaussian_return_returns_float():
    rng = np.random.default_rng(42)
    r = gaussian_return(rng)
    assert isinstance(r, float)


def test_gaussian_return_mean_close():
    rng = np.random.default_rng(42)
    samples = [gaussian_return(rng, mu=0.05, sigma=0.10) for _ in range(10000)]
    assert abs(np.mean(samples) - 0.05) < 0.01


def test_sample_market_return_two_point():
    rng = np.random.default_rng(42)
    config = {"use_two_point_return": True, "win_prob": 0.5, "win_return": 0.5, "loss_return": -0.4}
    values = {sample_market_return(rng, config) for _ in range(100)}
    assert 0.5 in values
    assert -0.4 in values


def test_sample_market_return_gaussian():
    rng = np.random.default_rng(42)
    config = {"return_process": "gaussian", "mu": 0.05, "sigma": 0.10}
    r = sample_market_return(rng, config)
    assert isinstance(r, float)


def test_sample_market_return_unknown_process():
    rng = np.random.default_rng(42)
    config = {"return_process": "unknown"}
    with pytest.raises(ValueError):
        sample_market_return(rng, config)
