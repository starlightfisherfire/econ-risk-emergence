"""Fixed allocation policies for analytic baseline."""

from __future__ import annotations

from typing import Callable


def fixed_allocation_policy(
    allocation: float,
    consumption: float = 0.0,
) -> Callable:
    """Return a policy that always uses the same allocation.

    Args:
        allocation: fixed risk allocation in [0, 1]
        consumption: fixed consumption ratio in [0, 1]

    Returns:
        callable policy(obs) -> dict with "allocation" and "consumption" keys
    """
    def policy(obs: dict) -> dict:
        return {"allocation": allocation, "consumption": consumption}
    return policy


def grid_fixed_policies(
    allocations: list[float],
    consumption: float = 0.0,
) -> list[Callable]:
    """Create a list of fixed allocation policies.

    Args:
        allocations: list of allocation values
        consumption: fixed consumption for all

    Returns:
        list of callable policies
    """
    return [fixed_allocation_policy(a, consumption) for a in allocations]
