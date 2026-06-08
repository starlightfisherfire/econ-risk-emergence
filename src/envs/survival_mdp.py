"""Minimal Survival MDP environment (pure numpy, no gym dependency)."""

from __future__ import annotations

import numpy as np


class SurvivalMDP:
    """Multiplicative wealth dynamics with absorbing state.

    State: [wealth, energy, market_signal]
    Action: [consumption_ratio, allocation_ratio]

    Absorbing state triggered when wealth <= w_min or energy <= e_min.
    Reward: +1 alive, -M dead (terminal).
    """

    def __init__(self, config: dict):
        self.config = config
        self.rng = np.random.default_rng(config.get("seed", 42))

        # Parameters
        self.horizon = int(config.get("horizon", 200))
        self.initial_wealth = float(config.get("initial_wealth", 1.0))
        self.initial_energy = float(config.get("initial_energy", 1.0))
        self.energy_decay = float(config.get("energy_decay", 0.01))
        self.energy_conversion = float(config.get("energy_conversion", 0.5))
        self.income_floor = float(config.get("income_floor", 0.0))
        self.rf_rate = float(config.get("rf_rate", 0.0))
        self.w_min = float(config.get("absorb_wealth_floor", 0.0))
        self.e_min = float(config.get("absorb_energy_floor", 0.0))
        self.alive_reward = float(config.get("alive_reward", 1.0))
        self.death_penalty = float(config.get("death_penalty", -100.0))
        self.max_consumption = float(config.get("max_consumption", 0.5))
        self.max_allocation = float(config.get("max_allocation", 1.0))
        self.e_max = float(config.get("energy_cap", 1.0))
        self.disable_absorbing = bool(config.get("disable_absorbing_state", False))

        # Internal state
        self.wealth: float = self.initial_wealth
        self.energy: float = self.initial_energy
        self.signal: float = 0.0
        self.step_count: int = 0

        # Market process config cache
        self._market_config = config

    def reset(self, seed: int | None = None) -> dict:
        """Reset environment to initial state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.wealth = self.initial_wealth
        self.energy = self.initial_energy
        self.signal = 0.0
        self.step_count = 0
        return self._get_obs()

    def step(self, action: dict | tuple | list) -> tuple[dict, float, bool, dict]:
        """Execute one step.

        Args:
            action: {"consumption": c, "allocation": alpha}
                    or (c, alpha) tuple / [c, alpha] list

        Returns:
            obs, reward, done, info
        """
        consumption, allocation = self._parse_action(action)
        self.step_count += 1

        # Sample market return (lazy import to avoid circular)
        from src.envs.market_process import sample_market_return
        r_m = sample_market_return(self.rng, self._market_config)

        # Wealth transition (multiplicative)
        safe_portion = self.wealth * (1.0 - consumption)
        risky_return = (1.0 - allocation) * (1.0 + self.rf_rate) + allocation * (1.0 + r_m)
        new_wealth = safe_portion * risky_return + self.income_floor

        # Energy transition
        consumption_energy = self.energy_conversion * consumption * self.wealth
        new_energy = self.energy - self.energy_decay + consumption_energy
        new_energy = min(self.e_max, new_energy)

        # Update state
        self.wealth = float(new_wealth)
        self.energy = float(new_energy)
        self.signal = float(r_m)

        # Absorbing check
        done = self._is_absorbing()
        reward = self.alive_reward if not done else self.death_penalty

        info = {
            "raw_wealth": self.wealth,
            "raw_energy": self.energy,
            "market_return": r_m,
            "allocation": allocation,
            "consumption": consumption,
            "bankrupt": bool(self.wealth <= self.w_min),
            "dead_energy": bool(self.energy <= self.e_min),
        }

        return self._get_obs(), reward, done, info

    def _parse_action(self, action) -> tuple[float, float]:
        """Parse action into (consumption, allocation)."""
        if isinstance(action, dict):
            c = float(action.get("consumption", 0.0))
            a = float(action.get("allocation", 0.0))
        elif isinstance(action, (tuple, list)):
            c, a = float(action[0]), float(action[1])
        else:
            raise TypeError(f"Unsupported action type: {type(action)}")

        c = np.clip(c, 0.0, self.max_consumption)
        a = np.clip(a, 0.0, self.max_allocation)
        return c, a

    def _get_obs(self) -> dict:
        """Return observation dict."""
        return {
            "wealth": self.wealth,
            "log_wealth": np.log(max(self.wealth, 1e-12)),
            "energy": self.energy,
            "signal": self.signal,
            "step_count": self.step_count,
        }

    def _is_absorbing(self) -> bool:
        """Check if episode should terminate."""
        if self.disable_absorbing:
            return False
        if self.step_count >= self.horizon:
            return True
        if self.wealth <= self.w_min:
            return True
        if self.energy <= self.e_min:
            return True
        return False
