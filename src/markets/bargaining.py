"""Bargaining and trade execution for the spatial market.

Trades are cleared at the Nash-bargaining price (simple average of bid, ask,
and transaction cost).
"""

import numpy as np

from .transaction_costs import compute_transaction_cost


def execute_bargain(
    buyer_id: int,
    seller_id: int,
    good: str,
    bid_price: float,
    ask_price: float,
    distance: float,
    transaction_cost: float,
    quantity: float,
    wealths: np.ndarray,
    inventories_A: np.ndarray,
    inventories_B: np.ndarray,
    rng: np.random.Generator,
) -> dict | None:
    """Execute a single trade via Nash bargaining.

    The **clearing price** is defined as the simple-average solution of the
    symmetric Nash bargaining problem:

        clearing_price = (bid_price + ask_price + transaction_cost) / 2

    The net payment from buyer to seller is ``clearing_price * quantity``,
    and a quantity of 1 unit of the good changes hands.

    Trades that fail validation (insufficient wealth, insufficient inventory,
    buyer == seller) return ``None``.

    Parameters
    ----------
    buyer_id : int
    seller_id : int
    good : {"A", "B"}
    bid_price : float
    ask_price : float
    distance : float
        Euclidean distance between buyer and seller (informational).
    transaction_cost : float
        Pre-computed transaction cost for this trade.
    quantity : float
        Number of units traded (typically 1.0).
    wealths : np.ndarray, shape (N,)
        Agent wealths.  **Mutated in-place.**
    inventories_A : np.ndarray, shape (N,)
        Agent inventories of good A.  **Mutated in-place.**
    inventories_B : np.ndarray, shape (N,)
        Agent inventories of good B.  **Mutated in-place.**
    rng : np.random.Generator
        (Reserved for future stochastic extensions; currently unused.)

    Returns
    -------
    dict or None
        Trade record with keys ``buyer, seller, good, clearing_price, quantity,
        distance, transaction_cost, bid_price, ask_price``, or ``None`` if the
        trade was invalid.
    """
    # ── validation ──────────────────────────────────────────────────────
    if buyer_id == seller_id:
        return None

    n = len(wealths)
    if buyer_id < 0 or buyer_id >= n or seller_id < 0 or seller_id >= n:
        return None

    if good == "A":
        inventory = inventories_A
    elif good == "B":
        inventory = inventories_B
    else:
        raise ValueError(f"Unknown good: {good!r}")

    if inventory[seller_id] < quantity:
        return None
    if wealths[buyer_id] < 0.0:
        return None
    if bid_price <= 0.0 or ask_price <= 0.0:
        return None

    # ── Nash bargaining clearing price ───────────────────────────────────
    clearing_price = (bid_price + ask_price + transaction_cost) / 2.0
    total_payment = clearing_price * quantity

    # Affordability check (buyer must be able to pay)
    if wealths[buyer_id] < total_payment:
        return None

    # ── mutate state ─────────────────────────────────────────────────────
    wealths[buyer_id] -= total_payment
    wealths[seller_id] += total_payment
    inventory[seller_id] -= quantity
    # buyer receives the good — store in inventory
    if good == "A":
        inventories_A[buyer_id] += quantity
    else:
        inventories_B[buyer_id] += quantity

    return {
        "buyer": buyer_id,
        "seller": seller_id,
        "good": good,
        "clearing_price": clearing_price,
        "quantity": quantity,
        "distance": distance,
        "transaction_cost": transaction_cost,
        "bid_price": bid_price,
        "ask_price": ask_price,
    }


def execute_trades(
    candidates_A: list,
    candidates_B: list,
    wealths: np.ndarray,
    inventories_A: np.ndarray,
    inventories_B: np.ndarray,
    transaction_cost_mode: str,
    kappa: float,
    positions: np.ndarray,
    t: int,
    good_names: list,
    rng: np.random.Generator,
) -> tuple:
    """Execute all candidate trades for a single time-step.

    Each candidate is processed in the order given.  Wealths and inventories
    are mutated in-place so that later trades see the updated state (sequential
    clearing).

    Parameters
    ----------
    candidates_A, candidates_B : list of tuple
        Candidate trade tuples as returned by
        :func:`~.spatial_matching.generate_candidate_pairs`.
    wealths : np.ndarray, shape (N,)
    inventories_A, inventories_B : np.ndarray, shape (N,)
    transaction_cost_mode : {"linear", "convex"}
    kappa : float
    positions : np.ndarray, shape (N, 2)
    t : int
        Current time-step (informational; may be logged).
    good_names : list of str
        Names of goods, e.g. ``["A", "B"]``.
    rng : np.random.Generator

    Returns
    -------
    trade_logs : list of dict
        All successfully executed trade records.
    wealths : np.ndarray
    inventories_A : np.ndarray
    inventories_B : np.ndarray
    """
    trade_logs = []

    # Process good A
    for buyer_id, seller_id, distance, bid_price, ask_price in candidates_A:
        tc = compute_transaction_cost(distance, kappa, mode=transaction_cost_mode)
        record = execute_bargain(
            buyer_id=buyer_id,
            seller_id=seller_id,
            good=good_names[0],
            bid_price=bid_price,
            ask_price=ask_price,
            distance=distance,
            transaction_cost=tc,
            quantity=1.0,
            wealths=wealths,
            inventories_A=inventories_A,
            inventories_B=inventories_B,
            rng=rng,
        )
        if record is not None:
            record["t"] = t
            trade_logs.append(record)

    # Process good B
    for buyer_id, seller_id, distance, bid_price, ask_price in candidates_B:
        tc = compute_transaction_cost(distance, kappa, mode=transaction_cost_mode)
        record = execute_bargain(
            buyer_id=buyer_id,
            seller_id=seller_id,
            good=good_names[1],
            bid_price=bid_price,
            ask_price=ask_price,
            distance=distance,
            transaction_cost=tc,
            quantity=1.0,
            wealths=wealths,
            inventories_A=inventories_A,
            inventories_B=inventories_B,
            rng=rng,
        )
        if record is not None:
            record["t"] = t
            trade_logs.append(record)

    return trade_logs, wealths, inventories_A, inventories_B
