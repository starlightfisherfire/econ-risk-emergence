"""Division of Labor Environment — Multi-agent dual-commodity production MDP.

Pure NumPy implementation, following the style of SurvivalMDP.
Each agent produces two goods (A, B) with effort allocation.
Survival constraint: energy > 0 and wealth > bankruptcy threshold.

Trait vector z_i is frozen during inner-loop learning.
"""

from __future__ import annotations

import numpy as np
from typing import Any


class DivisionOfLaborEnv:
    """Multi-agent dual-commodity production environment.

    State per agent i:
        wealth_i, energy_i, inventory_A_i, inventory_B_i,
        trait vector z_i, skill_A_i, skill_B_i, last_task_i, alive_i

    Actions per agent i (from policy):
        effort_A, effort_B, consume_A, consume_B

    Observation per agent i:
        [log_wealth, energy, inv_A, inv_B, z_i..., step_norm, last_task]
    """

    def __init__(self, config: dict):
        self.config = config
        self.rng = np.random.default_rng(config.get("seed", 42))

        # Population
        self.n_agents = int(config.get("n_agents", 16))
        self.horizon = int(config.get("horizon", 200))

        # Traits
        self.trait_dim = int(config.get("trait_dim", 2))

        # Initial values
        self.initial_wealth = float(config.get("initial_wealth", 1.0))
        self.initial_energy = float(config.get("initial_energy", 1.0))
        self.initial_inventory_A = float(config.get("initial_inventory_A", 0.0))
        self.initial_inventory_B = float(config.get("initial_inventory_B", 0.0))

        # Production
        self.productivity_A = float(config.get("productivity_A", 1.0))
        self.productivity_B = float(config.get("productivity_B", 1.0))
        self.skill_baseline = float(config.get("skill_baseline", 0.2))
        self.skill_direction_A = np.array(config.get("skill_direction_A", [1.0, 0.0]), dtype=np.float32)
        self.skill_direction_B = np.array(config.get("skill_direction_B", [0.0, 1.0]), dtype=np.float32)
        self.skill_scale = float(config.get("skill_scale", 0.5))

        # Survival
        self.basic_metabolism = float(config.get("basic_metabolism", 0.05))
        self.bankruptcy_threshold = float(config.get("bankruptcy_threshold", 0.01))
        self.energy_decay = float(config.get("energy_decay", 0.02))
        self.energy_conversion_consumption = float(config.get("energy_conversion_consumption", 0.3))
        self.energy_cap = float(config.get("energy_cap", 1.0))

        # Switch cost
        self.switch_cost = float(config.get("switch_cost", 0.1))
        self.cognitive_load_penalty = float(config.get("cognitive_load_penalty", 0.0))

        # Reward
        self.alive_reward = float(config.get("alive_reward", 1.0))
        self.death_penalty = float(config.get("death_penalty", -10.0))
        self.reward_mode = config.get("reward_mode", "individual_survival")

        # Internal state (set in reset)
        self.wealth: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.energy: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.inventory_A: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.inventory_B: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.traits: np.ndarray = np.zeros((self.n_agents, max(self.trait_dim, 1)), dtype=np.float32)
        self.skill_A: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.skill_B: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.last_task: np.ndarray = np.zeros(self.n_agents, dtype=np.int32)  # 0=A, 1=B, -1=neither
        self.alive: np.ndarray = np.ones(self.n_agents, dtype=bool)
        self.step_count: int = 0

        # Episode statistics
        self.production_A: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.production_B: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self.switch_events: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)

        # Observation dimension
        self._obs_dim = 4 + max(self.trait_dim, 1) + 2  # states + traits + step_norm + last_task

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def act_dim(self) -> int:
        return 4  # effort_A, effort_B, consume_A, consume_B

    def reset(
        self,
        seed: int | None = None,
        traits: np.ndarray | None = None,
    ) -> np.ndarray:
        """Reset environment.

        Args:
            seed: Random seed for reproducible resets.
            traits: Optional pre-set trait vectors (n_agents, trait_dim).
                    If None, random traits are sampled uniformly from [-1, 1].

        Returns:
            obs: (n_agents, obs_dim) observation array.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.wealth = np.full(self.n_agents, self.initial_wealth, dtype=np.float32)
        self.energy = np.full(self.n_agents, self.initial_energy, dtype=np.float32)
        self.inventory_A = np.full(self.n_agents, self.initial_inventory_A, dtype=np.float32)
        self.inventory_B = np.full(self.n_agents, self.initial_inventory_B, dtype=np.float32)

        if traits is not None:
            self.traits = np.array(traits, dtype=np.float32).reshape(self.n_agents, max(self.trait_dim, 1))
        else:
            self.traits = self.rng.uniform(-1.0, 1.0, size=(self.n_agents, max(self.trait_dim, 1))).astype(np.float32)

        self._update_skills()
        self.last_task = np.full(self.n_agents, -1, dtype=np.int32)
        self.alive = np.ones(self.n_agents, dtype=bool)
        self.step_count = 0

        self.production_A = np.zeros(self.n_agents, dtype=np.float32)
        self.production_B = np.zeros(self.n_agents, dtype=np.float32)
        self.switch_events = np.zeros(self.n_agents, dtype=np.float32)

        return self._get_obs()

    def _update_skills(self):
        """Compute agent skills from trait vectors."""
        if self.trait_dim == 0:
            self.skill_A = np.full(self.n_agents, self.skill_baseline, dtype=np.float32)
            self.skill_B = np.full(self.n_agents, self.skill_baseline, dtype=np.float32)
        else:
            # skill_X_i = skill_baseline + skill_scale * dot(z_i, direction_X)
            self.skill_A = (
                self.skill_baseline
                + self.skill_scale * np.clip(np.dot(self.traits, self.skill_direction_A), -1.0, 1.0)
            ).astype(np.float32)
            self.skill_B = (
                self.skill_baseline
                + self.skill_scale * np.clip(np.dot(self.traits, self.skill_direction_B), -1.0, 1.0)
            ).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Execute one step for all agents.

        Args:
            actions: (n_agents, 3) array with [effort_A, effort_B, consumption_share].
                     consumption_share ∈ [0, 1] splits consumption between A and B.
                     Effective: consume_A = consumption_share * metabolism * efficiency
                                consume_B = (1 - consumption_share) * metabolism * efficiency

        Returns:
            obs: (n_agents, obs_dim) observations
            rewards: (n_agents,) rewards
            dones: (n_agents,) terminal flags
            info: dict with step statistics
        """
        # Parse actions
        effort_A = np.clip(actions[:, 0], 0.0, 1.0).astype(np.float32)
        effort_B = np.clip(actions[:, 1], 0.0, 1.0).astype(np.float32)

        # Consumption params (columns 2, 3): consume_A, consume_B
        consume_A = np.clip(actions[:, 2], 0.0, 1.0).astype(np.float32)
        consume_B = np.clip(actions[:, 3], 0.0, 1.0).astype(np.float32)

        # Determine current primary task (0=A, 1=B)
        # Using threshold: if effort_A > effort_B * 1.5 → task A
        #                  if effort_B > effort_A * 1.5 → task B
        #                  else → balanced (-1)
        current_task = np.where(
            effort_A > effort_B * 1.5, 0,
            np.where(effort_B > effort_A * 1.5, 1, -1)
        ).astype(np.int32)

        # Switch cost: penalize task switching
        task_switched = (current_task != self.last_task) & (self.last_task >= 0) & self.alive
        switch_penalty = np.where(task_switched, self.switch_cost, 0.0).astype(np.float32)

        # Cognitive load penalty: penalize high effort on both tasks
        if self.cognitive_load_penalty > 0:
            joint_effort = effort_A * effort_B
            cognitive_penalty = self.cognitive_load_penalty * joint_effort * self.alive.astype(np.float32)
        else:
            cognitive_penalty = np.zeros(self.n_agents, dtype=np.float32)

        # Production
        prod_A = effort_A * self.skill_A * self.productivity_A * self.alive.astype(np.float32)
        prod_B = effort_B * self.skill_B * self.productivity_B * self.alive.astype(np.float32)

        self.inventory_A += prod_A
        self.inventory_B += prod_B

        # Consumption from inventory
        consume_cost = consume_A + consume_B  # abstract resource consumption
        consume_from_A = consume_A * self.basic_metabolism
        consume_from_B = consume_B * self.basic_metabolism

        self.inventory_A -= consume_from_A
        self.inventory_B -= consume_from_B

        # Energy update
        consumption_energy = self.energy_conversion_consumption * (consume_A + consume_B) * self.basic_metabolism
        energy_delta = -self.energy_decay + consumption_energy - switch_penalty - cognitive_penalty
        self.energy = np.clip(self.energy + energy_delta, 0.0, self.energy_cap)

        # Wealth update (simplified: wealth = energy + inventory value)
        inventory_value = (self.inventory_A + self.inventory_B) * 0.5
        self.wealth = np.clip(self.energy + inventory_value, 0.0, None)

        # Update last task
        self.last_task = np.where(self.alive, current_task, self.last_task)

        # Track episode statistics
        self.production_A += prod_A
        self.production_B += prod_B
        self.switch_events += task_switched.astype(np.float32)

        self.step_count += 1

        # Survival check
        newly_dead = (
            (self.energy <= 0.0) | (self.wealth <= self.bankruptcy_threshold)
        ) & self.alive
        self.alive = self.alive & ~newly_dead

        # Episode termination
        horizon_done = self.step_count >= self.horizon
        all_dead = not np.any(self.alive)
        done = horizon_done or all_dead

        # Rewards
        if self.reward_mode == "individual_survival":
            rewards = np.where(
                self.alive,
                self.alive_reward,
                np.where(newly_dead, self.death_penalty, 0.0)
            ).astype(np.float32)
        elif self.reward_mode == "group_survival_productivity":
            alive_count = np.sum(self.alive)
            group_survival_bonus = alive_count / self.n_agents
            total_output = np.sum(prod_A + prod_B) / max(self.n_agents, 1)
            rewards = np.where(
                self.alive,
                self.alive_reward + 0.1 * group_survival_bonus + 0.01 * total_output,
                np.where(newly_dead, self.death_penalty, 0.0)
            ).astype(np.float32)
        else:
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")

        dones = np.full(self.n_agents, done, dtype=bool)

        info = {
            "step": self.step_count,
            "alive_count": int(np.sum(self.alive)),
            "newly_dead": int(np.sum(newly_dead)),
            "total_production_A": float(np.sum(prod_A)),
            "total_production_B": float(np.sum(prod_B)),
            "switch_events": int(np.sum(task_switched)),
            "mean_wealth": float(np.mean(self.wealth[self.alive])) if np.any(self.alive) else 0.0,
            "episode_done": done,
        }

        return self._get_obs(), rewards, dones, info

    def _get_obs(self) -> np.ndarray:
        """Build observation array for all agents.

        Each agent observes:
            [log_wealth, energy, inv_A, inv_B, z_0, z_1, ..., step_norm, last_task]
        """
        obs_list = [
            np.log(np.maximum(self.wealth, 1e-12)),
            self.energy,
            self.inventory_A,
            self.inventory_B,
        ]

        # Trait entries (if trait_dim > 0)
        if self.trait_dim > 0:
            for d in range(self.trait_dim):
                obs_list.append(self.traits[:, d])
        else:
            obs_list.append(np.zeros(self.n_agents, dtype=np.float32))

        # Normalized step count
        obs_list.append(np.full(self.n_agents, self.step_count / max(self.horizon, 1), dtype=np.float32))

        # Last task (-1, 0, 1 normalized to [-1, 0, 1])
        obs_list.append(self.last_task.astype(np.float32))

        return np.stack(obs_list, axis=1).astype(np.float32)

    def copy_traits(self) -> np.ndarray:
        """Return a copy of the current trait vectors (for tracking)."""
        return self.traits.copy()

    def get_alive_mask(self) -> np.ndarray:
        """Return boolean array of alive agents."""
        return self.alive.copy()
