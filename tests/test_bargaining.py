"""Tests for bargaining module."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from src.markets.bargaining import execute_bargain, execute_trades
from src.markets.transaction_costs import compute_transaction_cost


def test_execute_bargain_success_good_A() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.5,
        transaction_cost=0.05, quantity=2.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )

    assert trade is not None
    assert trade["buyer"] == 0
    assert trade["seller"] == 1
    assert trade["good"] == "A"
    assert trade["quantity"] == 2.0
    expected_price = (1.0 + 0.8 + 0.05) / 2.0
    assert abs(trade["clearing_price"] - expected_price) < 0.01
    assert wealths[0] == pytest.approx(10.0 - 1.85, abs=0.01)
    assert wealths[1] == pytest.approx(5.0 + 1.85, abs=0.01)
    assert inv_A[1] == 8.0
    assert inv_A[0] == 2.0


def test_execute_bargain_success_good_B() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 0.0], dtype=np.float32)
    inv_B = np.array([0.0, 10.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="B",
        bid_price=1.5, ask_price=1.0, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )

    assert trade is not None
    assert trade["good"] == "B"
    expected_price = (1.5 + 1.0 + 0.0) / 2.0
    assert abs(trade["clearing_price"] - expected_price) < 0.01
    assert inv_B[1] == 9.0
    assert inv_B[0] == 1.0


def test_execute_bargain_exact_affordability() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([1.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.9, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )

    assert trade is not None
    assert wealths[0] == pytest.approx(1.0 - 0.95, abs=0.01)
    assert wealths[0] >= 0.0


def test_execute_bargain_same_buyer_seller() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=0, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None


def test_execute_bargain_insufficient_wealth() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([0.1, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.5,
        transaction_cost=0.05, quantity=2.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None


def test_execute_bargain_insufficient_inventory() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 0.5], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.5,
        transaction_cost=0.05, quantity=2.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None


def test_execute_bargain_zero_bid() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=0.0, ask_price=0.8, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None


def test_execute_bargain_zero_ask() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.0, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None


def test_execute_bargain_out_of_bounds() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0], dtype=np.float32)
    inv_A = np.array([5.0], dtype=np.float32)
    inv_B = np.array([0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=-1, seller_id=0, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.0,
        transaction_cost=0.0, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is None


def test_execute_bargain_unknown_good() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):
        execute_bargain(
            buyer_id=0, seller_id=1, good="C",
            bid_price=1.0, ask_price=0.8, distance=0.0,
            transaction_cost=0.0, quantity=1.0,
            wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
        )


def test_execute_bargain_no_nan_inf() -> None:
    rng = np.random.default_rng(0)
    wealths = np.array([10.0, 5.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0], dtype=np.float32)

    trade = execute_bargain(
        buyer_id=0, seller_id=1, good="A",
        bid_price=1.0, ask_price=0.8, distance=0.5,
        transaction_cost=0.05, quantity=1.0,
        wealths=wealths, inventories_A=inv_A, inventories_B=inv_B, rng=rng,
    )
    assert trade is not None
    assert not np.isnan(wealths[0])
    assert not np.isnan(wealths[1])
    assert not np.isnan(inv_A[1])
    assert not np.isinf(wealths[0])
    assert not np.isinf(inv_A[0])
    assert not np.isnan(trade["clearing_price"])


def test_execute_trades_empty() -> None:
    rng = np.random.default_rng(0)
    n = 4
    wealths = np.ones(n, dtype=np.float32) * 10.0
    inv_A = np.ones(n, dtype=np.float32) * 5.0
    inv_B = np.ones(n, dtype=np.float32) * 5.0
    positions = np.zeros((n, 2), dtype=np.float32)

    logs, w, ia, ib = execute_trades(
        candidates_A=[], candidates_B=[],
        wealths=wealths.copy(), inventories_A=inv_A.copy(),
        inventories_B=inv_B.copy(),
        transaction_cost_mode="linear", kappa=0.1,
        positions=positions, t=0, good_names=["A", "B"], rng=rng,
    )

    assert len(logs) == 0
    np.testing.assert_array_equal(w, wealths)
    np.testing.assert_array_equal(ia, inv_A)
    np.testing.assert_array_equal(ib, inv_B)


def test_execute_trades_sequential_clearing() -> None:
    rng = np.random.default_rng(3)
    n = 3
    wealths = np.array([10.0, 10.0, 10.0], dtype=np.float32)
    inv_A = np.array([0.0, 10.0, 10.0], dtype=np.float32)
    inv_B = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    positions = np.zeros((n, 2), dtype=np.float32)

    candidates_A = [
        (0, 1, 0.0, 1.5, 0.5),
        (0, 2, 0.0, 1.5, 0.5),
    ]

    logs, w, ia, ib = execute_trades(
        candidates_A=candidates_A, candidates_B=[],
        wealths=wealths.copy(), inventories_A=inv_A.copy(),
        inventories_B=inv_B.copy(),
        transaction_cost_mode="linear", kappa=0.0,
        positions=positions, t=0, good_names=["A", "B"], rng=rng,
    )

    assert len(logs) == 2
    assert ia[0] == 2.0
    assert w[0] == pytest.approx(8.0, abs=0.01)
