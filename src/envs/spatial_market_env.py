"""Spatial Market Environment — Multi-agent market with spatial constraints.

Pure NumPy implementation. Agents move in 2D space, post bids/asks, and
trade within a spatial radius. Survival constraint: energy > 0 and wealth > 
bankruptcy threshold.

Depends on:
    src.markets.spatial_matching  — candidate pair generation
    src.markets.bargaining        — trade execution
    src.markets.transaction_costs — friction costs
"""

from __future__ import annotations

import numpy as np
from typing import Any

from ..markets.spatial_matching import generate_candidate_pairs
from ..markets.bargaining import execute_trades
from ..markets.transaction_costs import compute_transaction_cost


class SpatialMarketEnv:
    """Multi-agent spatial market with two goods (A, B).

    State per agent i:
        wealth_i, energy_i, inventory_A_i, inventory_B_i,
        position (x_i, y_i), alive_i

    Actions per agent i (10-dim):
        [move_dx, move_dy, ask_A, ask_B, bid_A, bid_B,
         sell_qty_A, sell_qty_B, buy_qty_A, buy_qty_B]

    Observation per agent i (7-dim):
        [log_wealth, energy, inv_A, inv_B, x, y, step_norm]
    """

    IDX_MOVE_DX = 0
    IDX_MOVE_DY = 1
    IDX_ASK_A = 2
    IDX_ASK_B = 3
    IDX_BID_A = 4
    IDX_BID_B = 5
    IDX_SELL_A = 6
    IDX_SELL_B = 7
    IDX_BUY_A = 8
    IDX_BUY_B = 9

    def __init__(self, config: dict):
        self.config = config
        self.rng = np.random.default_rng(config.get("seed", 42))

        self.n_agents = int(config.get("n_agents", 64))
        self.horizon = int(config.get("horizon", 200))
        self.world_size = float(config.get("world_size", 10.0))

        self.observation_radius = float(config.get("observation_radius", 2.0))
        self.max_trade_radius = float(config.get("max_trade_radius", 1.5))
        self.movement_cost = float(config.get("movement_cost", 0.01))

        self.friction_kappa = float(config.get("friction_kappa", 0.1))
        self.transaction_cost_mode = config.get("transaction_cost_mode", "linear")

        self.initial_wealth = float(config.get("initial_wealth", 10.0))
        self.initial_energy = float(config.get("initial_energy", 5.0))
        self.initial_inventory_A = float(config.get("initial_inventory_A", 5.0))
        self.initial_inventory_B = float(config.get("initial_inventory_B", 5.0))

        self.basic_metabolism = float(config.get("basic_metabolism", 0.05))
        self.bankruptcy_threshold = float(config.get("bankruptcy_threshold", 0.01))
        self.energy_decay = float(config.get("energy_decay", 0.02))

        self.n_goods = int(config.get("n_goods", 2))
        self.good_names = config.get("good_names", ["A", "B"])

        self.policy_mode = config.get("policy_mode", "fixed")

        # State arrays
        self.wealths = np.zeros(self.n_agents, dtype=np.float32)
        self.energies = np.zeros(self.n_agents, dtype=np.float32)
        self.inventories_A = np.zeros(self.n_agents, dtype=np.float32)
        self.inventories_B = np.zeros(self.n_agents, dtype=np.float32)
        self.positions = np.zeros((self.n_agents, 2), dtype=np.float32)
        self.alive = np.ones(self.n_agents, dtype=bool)

        self._last_price_A = None
        self._last_price_B = None

        self.step_count = 0
        self.total_metabolism_cost = 0.0
        self.total_movement_cost = 0.0
        self.total_transaction_cost = 0.0

        self._obs_dim = 7
        self._action_dim = 10

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif "seed" in self.config:
            self.rng = np.random.default_rng(self.config["seed"])

        self.wealths = np.full(self.n_agents, self.initial_wealth, dtype=np.float32)
        self.energies = np.full(self.n_agents, self.initial_energy, dtype=np.float32)
        self.inventories_A = np.full(self.n_agents, self.initial_inventory_A, dtype=np.float32)
        self.inventories_B = np.full(self.n_agents, self.initial_inventory_B, dtype=np.float32)

        self.positions = self.rng.uniform(
            0.0, self.world_size, size=(self.n_agents, 2)
        ).astype(np.float32)

        self.alive = np.ones(self.n_agents, dtype=bool)
        self.step_count = 0

        self._last_price_A = None
        self._last_price_B = None

        self.total_metabolism_cost = 0.0
        self.total_movement_cost = 0.0
        self.total_transaction_cost = 0.0

        return self._get_obs()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        actions = np.asarray(actions, dtype=np.float32)

        move_dx = actions[:, self.IDX_MOVE_DX]
        move_dy = actions[:, self.IDX_MOVE_DY]
        ask_A = np.maximum(actions[:, self.IDX_ASK_A], 0.0)
        ask_B = np.maximum(actions[:, self.IDX_ASK_B], 0.0)
        bid_A = np.maximum(actions[:, self.IDX_BID_A], 0.0)
        bid_B = np.maximum(actions[:, self.IDX_BID_B], 0.0)

        sell_A = np.minimum(np.maximum(actions[:, self.IDX_SELL_A], 0.0), self.inventories_A)
        sell_B = np.minimum(np.maximum(actions[:, self.IDX_SELL_B], 0.0), self.inventories_B)
        buy_A = np.maximum(actions[:, self.IDX_BUY_A], 0.0)
        buy_B = np.maximum(actions[:, self.IDX_BUY_B], 0.0)

        alive_mask = self.alive
        move_dx = np.where(alive_mask, move_dx, 0.0)
        move_dy = np.where(alive_mask, move_dy, 0.0)

        # Movement
        max_move = 1.0
        move_dx = np.clip(move_dx, -max_move, max_move)
        move_dy = np.clip(move_dy, -max_move, max_move)

        self.positions[:, 0] += move_dx
        self.positions[:, 1] += move_dy
        self.positions = np.mod(self.positions, self.world_size)

        move_dist = np.sqrt(move_dx**2 + move_dy**2)
        move_cost_amount = move_dist * self.movement_cost * alive_mask.astype(np.float32)
        self.wealths -= move_cost_amount
        self.total_movement_cost += float(np.sum(move_cost_amount))

        # Trading
        trade_logs = []
        prices_A = []
        prices_B = []

        candidates_A, candidates_B = generate_candidate_pairs(
            positions=self.positions,
            asks_A=ask_A, asks_B=ask_B,
            bids_A=bid_A, bids_B=bid_B,
            max_radius=self.max_trade_radius,
            inventories_A=self.inventories_A,
            inventories_B=self.inventories_B,
            wealths=self.wealths,
            rng=self.rng,
        )

        trade_logs, self.wealths, self.inventories_A, self.inventories_B = execute_trades(
            candidates_A=candidates_A, candidates_B=candidates_B,
            wealths=self.wealths, inventories_A=self.inventories_A,
            inventories_B=self.inventories_B,
            transaction_cost_mode=self.transaction_cost_mode,
            kappa=self.friction_kappa, positions=self.positions,
            t=self.step_count, good_names=self.good_names, rng=self.rng,
        )

        for tl in trade_logs:
            if tl["good"] == self.good_names[0]:
                prices_A.append(tl["clearing_price"])
                self._last_price_A = tl["clearing_price"]
            elif tl["good"] == self.good_names[1]:
                prices_B.append(tl["clearing_price"])
                self._last_price_B = tl["clearing_price"]

        self.total_transaction_cost += float(sum(
            tl.get("transaction_cost", 0.0) for tl in trade_logs
        ))

        # Metabolism & Energy
        metabolism = self.basic_metabolism * alive_mask.astype(np.float32)
        self.wealths -= metabolism
        self.total_metabolism_cost += float(np.sum(metabolism))

        self.energies -= self.energy_decay * alive_mask.astype(np.float32)

        # Clamp
        self.wealths = np.maximum(self.wealths, 0.0)
        self.energies = np.maximum(self.energies, 0.0)
        self.inventories_A = np.maximum(self.inventories_A, 0.0)
        self.inventories_B = np.maximum(self.inventories_B, 0.0)

        self.step_count += 1

        # Survival check
        newly_dead = (
            (self.energies <= 0.0) | (self.wealths <= self.bankruptcy_threshold)
        ) & self.alive
        self.alive = self.alive & ~newly_dead

        self.wealths = np.where(self.alive, self.wealths, 0.0)
        self.energies = np.where(self.alive, self.energies, 0.0)
        self.inventories_A = np.where(self.alive, self.inventories_A, 0.0)
        self.inventories_B = np.where(self.alive, self.inventories_B, 0.0)

        # Rewards
        rewards = np.where(
            self.alive, 1.0, np.where(newly_dead, -10.0, 0.0)
        ).astype(np.float32)

        # Termination
        horizon_done = self.step_count >= self.horizon
        all_dead = not np.any(self.alive)
        done = horizon_done or all_dead
        dones = np.full(self.n_agents, done, dtype=bool)

        info = {
            "step": self.step_count,
            "alive_count": int(np.sum(self.alive)),
            "newly_dead": int(np.sum(newly_dead)),
            "episode_done": done,
            "trade_logs": trade_logs,
            "prices_A": prices_A,
            "prices_B": prices_B,
            "total_metabolism_cost": self.total_metabolism_cost,
            "total_movement_cost": self.total_movement_cost,
            "total_transaction_cost": self.total_transaction_cost,
        }

        return self._get_obs(), rewards, dones, info

    def _get_obs(self) -> np.ndarray:
        obs_list = [
            np.log(np.maximum(self.wealths, 1e-12)),
            self.energies,
            self.inventories_A,
            self.inventories_B,
            self.positions[:, 0],
            self.positions[:, 1],
            np.full(self.n_agents, self.step_count / max(self.horizon, 1), dtype=np.float32),
        ]
        return np.stack(obs_list, axis=1).astype(np.float32)

    def get_alive_mask(self) -> np.ndarray:
        return self.alive.copy()
