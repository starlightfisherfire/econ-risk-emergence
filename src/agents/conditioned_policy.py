"""Conditioned policies for Division of Labor environment.

Provides random, scripted (trait-conditioned), and PPO adapter policies.
All policies expect to receive obs array and trait vectors, producing actions.
"""

from __future__ import annotations

import numpy as np
from typing import Protocol


class Policy(Protocol):
    """Protocol for a multi-agent policy that maps obs → actions."""

    def select_actions(self, obs: np.ndarray, traits: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """Select actions for all agents.

        Args:
            obs: (n_agents, obs_dim) observation array
            traits: (n_agents, trait_dim) trait vectors
            alive: (n_agents,) boolean alive mask

        Returns:
            actions: (n_agents, act_dim) action array
        """
        ...


class RandomPolicy:
    """Uniform random policy, ignores obs and traits.

    Action space: [effort_A, effort_B, consume_A, consume_B] ∈ [0, 1]^4
    """

    def __init__(self, act_dim: int = 4, seed: int = 42):
        self.act_dim = act_dim
        self.rng = np.random.default_rng(seed)

    def select_actions(self, obs: np.ndarray, traits: np.ndarray, alive: np.ndarray) -> np.ndarray:
        n_agents = obs.shape[0]
        actions = self.rng.uniform(0.0, 1.0, size=(n_agents, self.act_dim)).astype(np.float32)
        # Dead agents take zero actions
        actions[~alive] = 0.0
        return actions


class TraitConditionedPolicy:
    """Simple scripted policy: effort allocation follows trait bias.

    effort_A ∝ sigmoid(skill_A - skill_B) → favors task with higher skill
    consume = fixed level
    """

    def __init__(
        self,
        skill_direction_A: np.ndarray | None = None,
        skill_direction_B: np.ndarray | None = None,
        consumption_base: float = 0.3,
        randomness: float = 0.1,
        seed: int = 42,
    ):
        self.skill_direction_A = skill_direction_A if skill_direction_A is not None else np.array([1.0, 0.0], dtype=np.float32)
        self.skill_direction_B = skill_direction_B if skill_direction_B is not None else np.array([0.0, 1.0], dtype=np.float32)
        self.consumption_base = consumption_base
        self.randomness = randomness
        self.rng = np.random.default_rng(seed)

    def select_actions(self, obs: np.ndarray, traits: np.ndarray, alive: np.ndarray) -> np.ndarray:
        n_agents = traits.shape[0]
        trait_dim = traits.shape[1]

        if trait_dim == 0:
            # No traits: equal effort
            effort_A = np.full(n_agents, 0.5, dtype=np.float32)
            effort_B = np.full(n_agents, 0.5, dtype=np.float32)
        else:
            # Compute skill bias from traits
            raw_A = np.dot(traits, self.skill_direction_A[:trait_dim])
            raw_B = np.dot(traits, self.skill_direction_B[:trait_dim])
            skill_diff = raw_A - raw_B

            # Sigmoid to get effort split
            effort_split = 1.0 / (1.0 + np.exp(-skill_diff))  # ∈ (0, 1)

            effort_A = effort_split * 0.8  # cap at 0.8 to leave space for consumption
            effort_B = (1.0 - effort_split) * 0.8

        # Add small random noise
        if self.randomness > 0:
            noise_A = self.rng.uniform(-self.randomness, self.randomness, size=n_agents)
            noise_B = self.rng.uniform(-self.randomness, self.randomness, size=n_agents)
            effort_A = np.clip(effort_A + noise_A, 0.0, 1.0).astype(np.float32)
            effort_B = np.clip(effort_B + noise_B, 0.0, 1.0).astype(np.float32)

        # Consumption: small fixed level
        consume_A = np.full(n_agents, self.consumption_base, dtype=np.float32)
        consume_B = np.full(n_agents, self.consumption_base, dtype=np.float32)

        actions = np.stack([effort_A, effort_B, consume_A, consume_B], axis=1).astype(np.float32)
        actions[~alive] = 0.0
        return actions


class PPOAdapterPolicy:
    """Adapter that wraps PPOAgent for the multi-agent division of labor setting.

    Reuses the existing PPO agent from src.agents.ppo_agent, resizing
    observation and action dimensions to match DivisionOfLaborEnv.
    """

    def __init__(self, ppo_agent, trait_dim: int = 2):
        self._ppo = ppo_agent
        self.trait_dim = trait_dim

    def select_actions(self, obs: np.ndarray, traits: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """Select actions using PPO agent, one agent at a time.

        Converts obs row to dict format expected by PPOAgent.select_action.
        """
        n_agents = obs.shape[0]
        actions = np.zeros((n_agents, 4), dtype=np.float32)

        for i in range(n_agents):
            if not alive[i]:
                continue

            # Convert row obs to dict (PPO agent expects dict)
            obs_dict = {
                "log_wealth": float(obs[i, 0]),
                "energy": float(obs[i, 1]),
                "inv_A": float(obs[i, 2]),
                "inv_B": float(obs[i, 3]),
                "signal": 0.0,  # Placeholder for compatibility
                "step_count": 0,
            }
            action_dict, _ = self._ppo.select_action(obs_dict)
            # Map to division action space
            actions[i, 0] = float(action_dict.get("consumption", 0.5))  # effort_A
            actions[i, 1] = float(action_dict.get("allocation", 0.5))   # effort_B
            actions[i, 2] = 0.3  # consume_A (fixed for now)
            actions[i, 3] = 0.3  # consume_B (fixed for now)

        return actions


def make_policy(config: dict) -> Policy:
    """Factory: create policy from config.

    Args:
        config: Full experiment config dict.

    Returns:
        A Policy instance.
    """
    ppo_cfg = config.get("ppo", {})
    if ppo_cfg.get("enabled", False):
        try:
            from src.agents.ppo_agent import PPOAgent
            obs_dim = ppo_cfg.get("obs_dim", 8)
            act_dim = ppo_cfg.get("act_dim", 4)
            ppo = PPOAgent(
                obs_dim=obs_dim,
                act_dim=act_dim,
                hidden=ppo_cfg.get("hidden", 64),
                lr=ppo_cfg.get("lr", 3e-4),
                gamma=ppo_cfg.get("gamma", 0.99),
                gae_lambda=ppo_cfg.get("gae_lambda", 0.95),
                clip_epsilon=ppo_cfg.get("clip_epsilon", 0.2),
                entropy_coeff=ppo_cfg.get("entropy_coeff", 0.01),
                value_coeff=ppo_cfg.get("value_coeff", 0.5),
                max_grad_norm=ppo_cfg.get("max_grad_norm", 0.5),
                n_epochs=ppo_cfg.get("n_epochs", 4),
                batch_size=ppo_cfg.get("batch_size", 64),
                act_limits=(0.8, 0.8),
            )
            return PPOAdapterPolicy(ppo, trait_dim=config.get("env", {}).get("trait_dim", 2))
        except ImportError:
            pass

    # Default: trait-conditioned scripted policy
    env_cfg = config.get("env", {})
    return TraitConditionedPolicy(
        skill_direction_A=np.array(env_cfg.get("skill_direction_A", [1.0, 0.0]), dtype=np.float32),
        skill_direction_B=np.array(env_cfg.get("skill_direction_B", [0.0, 1.0]), dtype=np.float32),
        consumption_base=0.3,
        randomness=0.05,
        seed=config.get("seed", 42),
    )
