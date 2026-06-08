"""Tests for CRRA fitting."""

import math
import pytest
from src.analysis.fit_crra import fit_behavioral_crra, fit_crra_from_samples
import numpy as np


def test_fit_behavioral_crra_valid():
    rho = fit_behavioral_crra(0.05, 0.01, 0.25)
    assert isinstance(rho, float)
    assert rho > 0


def test_fit_behavioral_crra_zero_allocation():
    rho = fit_behavioral_crra(0.05, 0.01, 0.0)
    assert math.isinf(rho)


def test_fit_behavioral_crra_negative_variance():
    with pytest.raises(ValueError):
        fit_behavioral_crra(0.05, -0.01, 0.25)


def test_fit_behavioral_crra_zero_variance():
    with pytest.raises(ValueError):
        fit_behavioral_crra(0.05, 0.0, 0.25)


def test_fit_crra_from_samples():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.05, 0.10, size=10000)
    rho = fit_crra_from_samples(returns, 1.0, rf_rate=0.0)
    assert isinstance(rho, float)
    assert rho > 0
