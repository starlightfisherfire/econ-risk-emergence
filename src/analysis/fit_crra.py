"""Behavioral CRRA coefficient fitting.

Computes the CRRA risk aversion coefficient implied by an observed
allocation in a given market environment.

rho_hat = (mu - r_f) / (alpha * sigma^2)
"""

import numpy as np


def fit_behavioral_crra(
    mean_excess_return: float,
    var_excess_return: float,
    allocation: float,
    eps: float = 1e-8,
) -> float:
    """Fit behavioral CRRA coefficient from observed allocation.

    Args:
        mean_excess_return: mu - r_f (expected excess return)
        var_excess_return: sigma^2 (variance of excess return)
        allocation: observed risk allocation alpha in [0, 1]
        eps: tolerance for near-zero allocation

    Returns:
        float: fitted CRRA coefficient rho_hat

    Raises:
        ValueError: if var_excess_return <= 0
    """
    if var_excess_return <= 0:
        raise ValueError(
            f"var_excess_return must be positive, got {var_excess_return}"
        )

    if abs(allocation) <= eps:
        return float("inf")

    return float(mean_excess_return / (allocation * var_excess_return))


def fit_crra_from_samples(
    returns: np.ndarray,
    allocation: float,
    rf_rate: float = 0.0,
    eps: float = 1e-8,
) -> float:
    """Fit CRRA from a sample of returns.

    Args:
        returns: array of market returns
        allocation: observed risk allocation
        rf_rate: risk-free rate
        eps: tolerance for near-zero allocation

    Returns:
        float: fitted CRRA coefficient
    """
    excess = returns - rf_rate
    mu = float(np.mean(excess))
    var = float(np.var(excess, ddof=1))
    return fit_behavioral_crra(mu, var, allocation, eps)
