"""Transaction cost functions for the spatial market.

Costs scale with the Euclidean distance between trading partners,
parameterised by a friction coefficient *kappa*.
"""


def compute_transaction_cost(
    distance: float, kappa: float, mode: str = "linear"
) -> float:
    """Compute transaction cost between two agents.

    Parameters
    ----------
    distance : float
        Euclidean distance between the two agents.
    kappa : float
        Friction coefficient (κ ≥ 0).  Larger κ → larger spatial friction.
    mode : {"linear", "convex"}
        Functional form:
        - ``"linear"``  :  cost = κ · d
        - ``"convex"``  :  cost = κ · d²

    Returns
    -------
    float
        Transaction cost (always ≥ 0).

    Raises
    ------
    ValueError
        If *mode* is not one of the recognised strings.
    """
    if mode == "linear":
        return kappa * distance
    elif mode == "convex":
        return kappa * distance * distance  # distance**2
    else:
        raise ValueError(f"Unknown transaction cost mode: {mode!r}")
