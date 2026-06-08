"""Market return processes for Survival MDP."""

import numpy as np


def two_point_return(
    rng: np.random.Generator,
    win_prob: float = 0.5,
    win_return: float = 0.5,
    loss_return: float = -0.4,
) -> float:
    """Sample from two-point return distribution.

    Args:
        rng: numpy random generator
        win_prob: probability of win
        win_return: return when winning (e.g. 0.5 = +50%)
        loss_return: return when losing (e.g. -0.4 = -40%)

    Returns:
        A single return value.
    """
    if rng.random() < win_prob:
        return float(win_return)
    return float(loss_return)


def gaussian_return(
    rng: np.random.Generator,
    mu: float = 0.05,
    sigma: float = 0.10,
) -> float:
    """Sample from Gaussian return distribution.

    Args:
        rng: numpy random generator
        mu: mean return
        sigma: standard deviation of return

    Returns:
        A single return value.
    """
    return float(rng.normal(mu, sigma))


def sample_market_return(
    rng: np.random.Generator,
    config: dict,
) -> float:
    """Sample a market return based on config.

    Args:
        rng: numpy random generator
        config: dict with market process parameters

    Returns:
        A single return value.
    """
    if config.get("use_two_point_return", False):
        return two_point_return(
            rng=rng,
            win_prob=config.get("win_prob", 0.5),
            win_return=config.get("win_return", 0.5),
            loss_return=config.get("loss_return", -0.4),
        )

    return_process = config.get("return_process", "gaussian")
    if return_process == "gaussian":
        return gaussian_return(
            rng=rng,
            mu=config.get("mu", 0.05),
            sigma=config.get("sigma", 0.10),
        )
    raise ValueError(f"Unknown return_process: {return_process}")
